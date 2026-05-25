"""
despacho.py — Simulacao de despacho horario do sistema hibrido.

Suporta as 30 configuracoes catalogadas em configuracoes.py (6 grupos).
O despacho eh dirigido pelo dicionario booleano de fontes ativas de cada
configuracao: {"diesel", "fv", "bateria", "eolica", "hidro"}.

Para configuracoes sem diesel o modelo NAO falha quando as renovaveis +
bateria nao conseguem atender a demanda: registra o deficit horario em
'deficit_kW' e contabiliza o 'deficit_percentual' no resultado.

Flag MODO_STRESS:
  - Quando True, reduz a capacidade da bateria em 40% e aumenta a carga
    noturna (00-06h e 22-24h) em 20%. Usado como analise de sensibilidade.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
import pandas as pd

from cenarios import Cenario
from configuracoes import ConfiguracaoSistema, get as get_config
from fontes_renovaveis import (
    MANAUS_T_MEDIA_C,
    ModeloBateria,
    ModeloEolico,
    ModeloFotovoltaico,
    ModeloGeradorDiesel,
    ModeloHidrocinetica,
)

# Lista base usada em loops externos
# Originais (sem hidro): C1..C14 (14 configs)
# Lista de codigos a iterar no despacho. Fonte de verdade:
# `configuracoes.CODIGOS` (C1..C30, 30 topologias fisicas).
# A solucao otima do LP/MILP usa sentinela "OTIMO" (NAO entry do catalogo).
from configuracoes import (CODIGOS as _CODIGOS_CATALOGO,  # noqa: E402
                            get as _get_cfg)
CONFIGURACOES = list(_CODIGOS_CATALOGO)                      # C1..C30
CONFIGURACOES_HIDRO = [c for c in CONFIGURACOES
                       if _get_cfg(c).tem_hidro]             # subset com hidro
# Alias legacy: CONFIGURACOES_BASE = todas (era "sem hidro" antes; agora
# o catalogo nao separa mais por hidro como dois blocos, entao alias = total)
CONFIGURACOES_BASE = list(CONFIGURACOES)

# Mantem constante para quem quiser acionar diesel por SoC baixo
SOC_CRITICO = 0.30

# Flag de analise de sensibilidade
MODO_STRESS: bool = False
STRESS_FATOR_BATERIA: float = 0.60
STRESS_FATOR_CARGA_NOTURNA: float = 1.20
STRESS_HORAS_NOTURNAS = set(range(0, 6)) | set(range(22, 24))


@dataclass
class ResultadoDespacho:
    configuracao: str            # nome, ex.: "DIESEL+FV+BAT"
    codigo_config: str           # codigo, ex.: "C6"
    familia: int                 # 1..4
    cenario: str
    df: pd.DataFrame
    consumo_diesel_L_ano: float = 0.0
    energia_fv_util_kWh: float = 0.0
    energia_fv_curtail_kWh: float = 0.0
    energia_eol_util_kWh: float = 0.0
    energia_eol_curtail_kWh: float = 0.0
    energia_hidro_util_kWh: float = 0.0
    energia_hidro_curtail_kWh: float = 0.0
    energia_diesel_kWh: float = 0.0
    energia_bat_desc_kWh: float = 0.0
    energia_bat_carga_kWh: float = 0.0
    horas_motor_ligado: float = 0.0
    deficit_total_kWh: float = 0.0
    deficit_percentual: float = 0.0     # deficit / carga_total * 100
    indice_confiabilidade: float = 100.0  # 100 - deficit_percentual
    fracao_renovavel: float = 0.0
    energia_carga_kWh: float = 0.0
    modo_stress: bool = False


def aplicar_stress_carga(carga: np.ndarray,
                         fator_noturno: float = STRESS_FATOR_CARGA_NOTURNA) -> np.ndarray:
    out = carga.copy()
    hora_dia = np.arange(len(out)) % 24
    mask = np.isin(hora_dia, sorted(STRESS_HORAS_NOTURNAS))
    out[mask] = out[mask] * fator_noturno
    return out


def _to_config(c: Union[str, ConfiguracaoSistema]) -> ConfiguracaoSistema:
    if isinstance(c, ConfiguracaoSistema):
        return c
    return get_config(c)


def simular_despacho(
    configuracao: Union[str, ConfiguracaoSistema],
    cenario: Cenario,
    meteo: pd.DataFrame,
    fv: ModeloFotovoltaico,
    eolica: ModeloEolico,
    bateria: ModeloBateria,
    diesel: ModeloGeradorDiesel,
    ano_operacao: int = 1,
    dt_h: float = 1.0,
    hidro: ModeloHidrocinetica = None,
) -> ResultadoDespacho:
    cfg = _to_config(configuracao)
    has_diesel = cfg.tem_diesel
    has_fv = cfg.tem_fv
    has_eol = cfg.tem_eolica
    has_bat = cfg.tem_bateria
    has_hid = cfg.tem_hidro and (hidro is not None)

    carga = cenario.carga_kW_horaria
    if MODO_STRESS:
        carga = aplicar_stress_carga(carga)
    n = len(carga)

    P_fv_disp = (
        fv.potencia_horaria(meteo["GHI_W_m2"].to_numpy(),
                            meteo["T_amb_C"].to_numpy(), ano=ano_operacao)
        if has_fv else np.zeros(n)
    )
    P_eol_disp = (
        eolica.potencia_horaria(meteo["v_vento_10m_ms"].to_numpy(), ano=ano_operacao)
        if has_eol else np.zeros(n)
    )
    P_hid_disp = (
        hidro.potencia_horaria(meteo["v_rio_ms"].to_numpy(), ano=ano_operacao)
        if has_hid else np.zeros(n)
    )

    if has_bat:
        bateria.reset()

    P_fv_util = np.zeros(n)
    P_fv_curt = np.zeros(n)
    P_eol_util = np.zeros(n)
    P_eol_curt = np.zeros(n)
    P_hid_util = np.zeros(n)
    P_hid_curt = np.zeros(n)
    P_bat_desc = np.zeros(n)
    P_bat_carga = np.zeros(n)
    P_diesel = np.zeros(n)
    SoC = np.zeros(n)
    deficit = np.zeros(n)
    consumo_L = np.zeros(n)

    for i in range(n):
        demanda = carga[i]
        P_fv_h = P_fv_disp[i]
        P_eol_h = P_eol_disp[i]
        P_hid_h = P_hid_disp[i]
        renov_disp = P_fv_h + P_eol_h + P_hid_h

        renov_para_carga = min(renov_disp, demanda)
        excedente_renov = max(renov_disp - demanda, 0.0)
        deficit_apos_renov = max(demanda - renov_disp, 0.0)

        # Particao do uso renovavel entre FV / EOL / HID
        if renov_disp > 0:
            frac_fv = P_fv_h / renov_disp
            frac_eol = P_eol_h / renov_disp
            frac_hid = P_hid_h / renov_disp
        else:
            frac_fv = frac_eol = frac_hid = 0.0

        fv_usada = renov_para_carga * frac_fv
        eol_usada = renov_para_carga * frac_eol
        hid_usada = renov_para_carga * frac_hid

        fv_excedente = excedente_renov * frac_fv
        eol_excedente = excedente_renov * frac_eol
        hid_excedente = excedente_renov * frac_hid

        if has_bat and excedente_renov > 0:
            aceita = bateria.carregar(excedente_renov, dt_h, ano=ano_operacao)
            P_bat_carga[i] = aceita / dt_h
            frac_aceita = aceita / excedente_renov
            fv_usada += fv_excedente * frac_aceita
            eol_usada += eol_excedente * frac_aceita
            hid_usada += hid_excedente * frac_aceita
            fv_curt = fv_excedente * (1 - frac_aceita)
            eol_curt = eol_excedente * (1 - frac_aceita)
            hid_curt = hid_excedente * (1 - frac_aceita)
        else:
            fv_curt = fv_excedente
            eol_curt = eol_excedente
            hid_curt = hid_excedente

        restante = deficit_apos_renov
        if restante > 0 and has_bat:
            entregue = bateria.descarregar(restante, dt_h, ano=ano_operacao)
            P_bat_desc[i] = entregue / dt_h
            restante -= entregue

        if restante > 0 and has_diesel:
            P_motor = min(restante, diesel.pot_nominal_kW)
            P_diesel[i] = P_motor
            consumo_L[i] = diesel.consumo_litros_hora(P_motor) * dt_h
            restante -= P_motor

        if restante > 0:
            deficit[i] = restante

        P_fv_util[i] = fv_usada
        P_eol_util[i] = eol_usada
        P_hid_util[i] = hid_usada
        P_fv_curt[i] = fv_curt
        P_eol_curt[i] = eol_curt
        P_hid_curt[i] = hid_curt
        SoC[i] = bateria.SoC if has_bat else 0.0

    energia_carga = float((carga * dt_h).sum())
    energia_diesel = float((P_diesel * dt_h).sum())
    energia_deficit = float((deficit * dt_h).sum())
    deficit_pct = (energia_deficit / energia_carga * 100.0) if energia_carga > 0 else 0.0
    confiab = 100.0 - deficit_pct
    if energia_carga > 0:
        frac_renov = max(
            (energia_carga - energia_diesel - energia_deficit) / energia_carga,
            0.0,
        )
    else:
        frac_renov = 0.0

    df = pd.DataFrame({
        "hora_ano": np.arange(n),
        "carga_kW": carga,
        "P_fv_kW": P_fv_util,
        "P_fv_curtail_kW": P_fv_curt,
        "P_eol_kW": P_eol_util,
        "P_eol_curtail_kW": P_eol_curt,
        "P_hid_kW": P_hid_util,
        "P_hid_curtail_kW": P_hid_curt,
        "P_bat_desc_kW": P_bat_desc,
        "P_bat_carga_kW": P_bat_carga,
        "P_diesel_kW": P_diesel,
        "SoC": SoC,
        "deficit_kW": deficit,
        "deficit_kwh": deficit * dt_h,
        "deficit_percentual": np.where(
            carga > 0, deficit / np.maximum(carga, 1e-12) * 100.0, 0.0
        ),
        "consumo_diesel_L": consumo_L,
    })

    return ResultadoDespacho(
        configuracao=cfg.nome,
        codigo_config=cfg.codigo,
        familia=cfg.familia,
        cenario=cenario.codigo,
        df=df,
        consumo_diesel_L_ano=float(consumo_L.sum()),
        energia_fv_util_kWh=float((P_fv_util * dt_h).sum()),
        energia_fv_curtail_kWh=float((P_fv_curt * dt_h).sum()),
        energia_eol_util_kWh=float((P_eol_util * dt_h).sum()),
        energia_eol_curtail_kWh=float((P_eol_curt * dt_h).sum()),
        energia_hidro_util_kWh=float((P_hid_util * dt_h).sum()),
        energia_hidro_curtail_kWh=float((P_hid_curt * dt_h).sum()),
        energia_diesel_kWh=energia_diesel,
        energia_bat_desc_kWh=float((P_bat_desc * dt_h).sum()),
        energia_bat_carga_kWh=float((P_bat_carga * dt_h).sum()),
        horas_motor_ligado=float((P_diesel > 0).sum()) * dt_h,
        deficit_total_kWh=energia_deficit,
        deficit_percentual=deficit_pct,
        indice_confiabilidade=confiab,
        fracao_renovavel=frac_renov,
        energia_carga_kWh=energia_carga,
        modo_stress=MODO_STRESS,
    )


def construir_sistema_padrao(cenario: Cenario, bsfc_g_kWh: float,
                              bonus_PR_fv: float = 1.0,
                              temperatura_bat_C: float = MANAUS_T_MEDIA_C,
                              mapa_bsfc=None) -> dict:
    """Dimensiona as fontes para cada cenario.

    Parameters
    ----------
    cenario : Cenario
        Cenario com pot_fv_max_kWp, consumo_anual_kWh, pico_kW, altura_hub_eolico_m.
    bsfc_g_kWh : float
        BSFC plena carga do diesel (do simulador 0D). Usado como fallback
        quando mapa_bsfc=None.
    bonus_PR_fv : float, default 1.0
        Multiplicador de PR do FV (modo Rio Negro = 1.07 por resfriamento
        natural sobre agua).
    temperatura_bat_C : float, default MANAUS_T_MEDIA_C (27.3)
        Temperatura ambiente media para a bateria. Acelera degradacao
        calendario via Arrhenius.
    mapa_bsfc : pd.DataFrame, optional
        Mapa BSFC tabulado do 0D (saida de motor_0d.construir_mapa_bsfc).
        Quando fornecido, o ModeloGeradorDiesel interpola este mapa em
        vez de usar a curva U fenomenologica. Recomendado para acoplar
        a fisica completa do motor ao despacho horario.
    """
    pot_fv = cenario.pot_fv_max_kWp
    consumo_medio_kW = cenario.consumo_anual_kWh / 8760.0
    capacidade_bat_kWh = max(4.0 * consumo_medio_kW, 3.5)
    if MODO_STRESS:
        capacidade_bat_kWh *= STRESS_FATOR_BATERIA
    pot_nominal_diesel = max(cenario.pico_kW * 1.5, 3.0)

    return {
        "fv": ModeloFotovoltaico(pot_instalada_kWp=pot_fv,
                                  bonus_PR=bonus_PR_fv),
        "eolica": ModeloEolico(pot_nominal_kW=1.0,
                               altura_hub_m=cenario.altura_hub_eolico_m),
        "bateria": ModeloBateria(capacidade_kWh=capacidade_bat_kWh,
                                  temperatura_media_C=temperatura_bat_C),
        "diesel": ModeloGeradorDiesel(pot_nominal_kW=pot_nominal_diesel,
                                      BSFC_g_kWh=bsfc_g_kWh,
                                      mapa_bsfc=mapa_bsfc),
        "hidro": ModeloHidrocinetica(pot_nominal_kW=1.0),
    }


if __name__ == "__main__":
    import sys as _sys
    from cenarios import construir_cenarios
    from meteorologia import gerar_tmy_manaus

    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()

    modos = [("BASE", False), ("STRESS", True)] if "--stress" in _sys.argv else [("BASE", False)]
    for nome_modo, flag in modos:
        globals()["MODO_STRESS"] = flag
        print(f"\n############## MODO {nome_modo} ##############")
        for cod in ["A", "B", "C"]:
            cen = cenarios[cod]
            sysd = construir_sistema_padrao(cen, bsfc_g_kWh=218.4)
            print(f"\n=== Cenario {cod} — {cen.nome} "
                  f"(carga base {cen.consumo_anual_kWh:,.0f} kWh/ano) ===")
            for cod_cfg in CONFIGURACOES:
                fresh_bat = sysd["bateria"].clone_com_capacidade(
                    sysd["bateria"].capacidade_kWh)
                r = simular_despacho(cod_cfg, cen, meteo, sysd["fv"], sysd["eolica"],
                                     fresh_bat, sysd["diesel"],
                                     hidro=sysd.get("hidro"))
                print(f"  {cod_cfg:4s} {r.configuracao:22s} "
                      f"diesel={r.consumo_diesel_L_ano:6.0f} L | "
                      f"renov={r.fracao_renovavel*100:5.1f}% | "
                      f"deficit={r.deficit_percentual:5.2f}% | "
                      f"confiab={r.indice_confiabilidade:6.2f}%")
