"""
progressao_linear.py — Projecao dos indicadores exergoeconomicos do
sistema hibrido (FV + BAT + EOL + HIDROCINETICA + diesel) ao longo da
vida util do projeto (default 15 anos; sensibilidade 10/15/25 a).

Baseline do VPL = operar 100% com diesel (baseline tecnicamente correta para
flutuantes isolados sem acesso a rede). VPL positivo indica que a configuracao
hibrida e mais barata que o diesel puro ao longo do horizonte.

Incorpora:
  - Degradacao dos componentes (FV, bateria, eolica, hidrocinetica) por ano
  - Substituicao programada (inversor, bateria, eolica, hidro conforme horizonte)
  - Reajuste do preco do diesel (inflacao energetica real acima da IPCA)
  - Payback simples e descontado (vs diesel puro)
  - LCOE ao longo dos anos
  - Emissoes acumuladas de CO2

IMPORTANTE: para configs com hidrocinetica (C15-C31), `projetar_configuracao`
exige o kwarg `hidro=ModeloHidrocinetica` para propagar corretamente CAPEX,
OM, E_hid_kWh e substituicao da turbina ao longo do horizonte. Sem o kwarg,
o DataFrame retornado tera E_hid_kWh=0 e capex_hid=0 (comportamento
defensivo). Cobertura: tests/test_hidrocinetica_pipeline.py.

Saida: DataFrame ano-a-ano com ano, E_fv_kWh, E_eol_kWh, E_hid_kWh, E_bat_kWh,
       E_diesel_kWh, om_*_R, custo_op_R, custo_capex_substituicao_R,
       fluxo_nominal_R, vpl_acumulado_R, LCOE_R_por_kWh, co2_acumulado_ton.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from cenarios import Cenario
from configuracoes import get as get_config
from despacho import ResultadoDespacho, simular_despacho
from exergoeconomia import ParametrosExergoEconomicos
from fontes_renovaveis import (ModeloBateria, ModeloEolico,
                                ModeloFotovoltaico, ModeloGeradorDiesel,
                                ModeloHidrocinetica)
from indicadores_financeiros import (calcular_indicadores_completos,
                                     receita_carbono_anual_R)


@dataclass
class ParametrosProjecao:
    """Parametros para a projecao de longo prazo.

    Horizonte default de 15 anos para flutuantes amazonicos (corrosao alta,
    oscilacao do rio, vida util da bateria LFP e inversor). Analise de
    sensibilidade: 10 (pessimista), 15 (base), 25 (nominal FV).

    O preco do credito de carbono e externo ao custo social do CO2: enquanto
    o custo social penaliza emissoes (interno ao objetivo), o credito monetiza
    CO2 evitado em mercado regulado/voluntario (receita externa). Default 0
    desabilita a feature; valores tipicos para projecao academica:
      * 30-80 R$/ton: mercado voluntario VCS/GS
      * 100-300 R$/ton: BR-MRR (regulado, projecao 2028+)
      * 250-400 R$/ton: EU-ETS (referencia)
    """
    vida_anos: int = 15
    reajuste_real_diesel_aa: float = 0.02  # 2% ao ano acima do IPCA
    reajuste_real_tarifa_aa: float = 0.015
    ano_substituir_inversor: int = 11
    ano_substituir_bateria: int = 12
    ano_substituir_eolica: int = 20
    ano_substituir_hidro: int = 20  # turbina hidrocinetica: 20 anos vida util
    frac_custo_inversor: float = 0.20  # 20% do CAPEX FV
    preco_credito_carbono_R_ton: float = 0.0  # 0 desabilita; ver docstring


def _reexecutar_despacho(
    configuracao: str, cenario: Cenario, meteo: pd.DataFrame,
    fv: ModeloFotovoltaico, eolica: ModeloEolico,
    capacidade_bat_kWh: float, diesel: ModeloGeradorDiesel,
    ano: int,
    bat_template: Optional[ModeloBateria] = None,
    hidro: Optional[ModeloHidrocinetica] = None,
) -> ResultadoDespacho:
    """Roda despacho com fontes degradadas para o ano especificado.

    Se bat_template for fornecido, clona seus parametros (temperatura, DoD,
    ciclos) preservando a configuracao do banco. Caso contrario, usa
    defaults (sem aceleracao termica).
    """
    if bat_template is not None:
        bat = bat_template.clone_com_capacidade(capacidade_bat_kWh)
    else:
        bat = ModeloBateria(capacidade_kWh=capacidade_bat_kWh)
    return simular_despacho(configuracao, cenario, meteo, fv, eolica, bat,
                             diesel, ano_operacao=ano, hidro=hidro)


def calcular_baseline_diesel(
    cenario: Cenario, meteo: pd.DataFrame,
    diesel: ModeloGeradorDiesel,
    p_eco: ParametrosExergoEconomicos,
    p_proj: ParametrosProjecao,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
) -> dict:
    """Custo operacional anual do cenario operando 100% com diesel.

    Retorna dict com:
      custo_op_ano: array (vida_anos,) custo operacional
      capex_diesel: CAPEX inicial do grupo gerador
      co2_ton_ano: emissao anual CO2 (constante)
      consumo_L_ano: litros/ano (constante)
      energia_diesel_kWh: kWh entregues (constante)
    """
    fv_dummy = ModeloFotovoltaico(pot_instalada_kWp=0.001)
    eol_dummy = ModeloEolico(pot_nominal_kW=0.001)
    bat_dummy = ModeloBateria(capacidade_kWh=0.001)
    r = simular_despacho("DIESEL", cenario, meteo, fv_dummy, eol_dummy,
                         bat_dummy, diesel, ano_operacao=1)
    capex_diesel = diesel.pot_nominal_kW * p_eco.capex_diesel_R_kW_efetivo
    custo_op_ano = np.zeros(p_proj.vida_anos)
    for idx, ano in enumerate(range(1, p_proj.vida_anos + 1)):
        preco_d = p_eco.preco_diesel_R_L * (1 + p_proj.reajuste_real_diesel_aa) ** (ano - 1)
        om = capex_diesel * p_eco.om_diesel_pct + p_eco.om_diesel_R_hora * r.horas_motor_ligado
        comb = r.consumo_diesel_L_ano * preco_d
        m_CO2_ton = co2_g_kWh * r.energia_diesel_kWh / 1e6
        m_NOx = nox_g_kWh * r.energia_diesel_kWh / 1000.0
        m_F = fuligem_g_kWh * r.energia_diesel_kWh / 1000.0
        amb = (m_CO2_ton * p_eco.custo_CO2_R_ton
               + m_NOx * p_eco.custo_NOx_R_kg
               + m_F * p_eco.custo_fuligem_R_kg)
        custo_op_ano[idx] = om + comb + amb
    return {
        "custo_op_ano": custo_op_ano,
        "capex_diesel": capex_diesel,
        "co2_ton_ano": co2_g_kWh * r.energia_diesel_kWh / 1e6,
        "consumo_L_ano": r.consumo_diesel_L_ano,
        "energia_diesel_kWh": r.energia_diesel_kWh,
        "horas_motor": r.horas_motor_ligado,
    }


def projetar_configuracao(
    configuracao: str,
    cenario: Cenario,
    meteo: pd.DataFrame,
    fv: ModeloFotovoltaico,
    eolica: ModeloEolico,
    bateria_cap_kWh: float,
    diesel: ModeloGeradorDiesel,
    p_eco: ParametrosExergoEconomicos,
    p_proj: ParametrosProjecao,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    baseline_diesel: Optional[dict] = None,
    hidro: Optional[ModeloHidrocinetica] = None,
) -> pd.DataFrame:
    """Retorna DataFrame com projecao ano-a-ano.

    Se baseline_diesel=None, e calculada internamente rodando o cenario em
    DIESEL puro. Passar pre-computada acelera main.py.
    """
    if baseline_diesel is None:
        baseline_diesel = calcular_baseline_diesel(
            cenario, meteo, diesel, p_eco, p_proj,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh)

    # Rodamos o despacho apenas em anos-chave para nao explodir tempo;
    # interpolamos para os demais. Anos-chave ajustados ao horizonte.
    anos_chave_nominais = [1, 5, 10, 15, 20, 25]
    anos_chave = sorted(set(a for a in anos_chave_nominais if a <= p_proj.vida_anos)
                        | {1, p_proj.vida_anos})
    resultados_chave = {}
    for ano in anos_chave:
        r = _reexecutar_despacho(configuracao, cenario, meteo, fv, eolica,
                                 bateria_cap_kWh, diesel, ano, hidro=hidro)
        resultados_chave[ano] = r

    # Interpola consumo diesel, energia_fv, etc. para todos os anos
    def interp(campo: str) -> np.ndarray:
        x = np.array(anos_chave)
        y = np.array([getattr(resultados_chave[a], campo) for a in anos_chave])
        return np.interp(np.arange(1, p_proj.vida_anos + 1), x, y)

    diesel_L = interp("consumo_diesel_L_ano")
    horas_motor = interp("horas_motor_ligado")
    E_fv_util = interp("energia_fv_util_kWh")
    E_eol_util = interp("energia_eol_util_kWh")
    E_hid_util = interp("energia_hidro_util_kWh")
    E_bat = interp("energia_bat_desc_kWh")
    E_diesel = interp("energia_diesel_kWh")

    # Lookup booleano de fontes (aceita codigo C1..C31 ou nome)
    try:
        cfg_obj = get_config(configuracao)
        tem_fv = cfg_obj.tem_fv
        tem_eol = cfg_obj.tem_eolica
        tem_bat = cfg_obj.tem_bateria
        tem_diesel = cfg_obj.tem_diesel
        tem_hidro = cfg_obj.tem_hidro
    except KeyError:
        cfg_obj = None
        tem_fv = "FV" in configuracao
        tem_eol = "EOL" in configuracao
        tem_bat = "BAT" in configuracao
        tem_diesel = "DIESEL" in configuracao
        tem_hidro = "HID" in configuracao

    # CAPEX inicial — usa EFETIVO (com fator logistico amazonia + estrutura
    # flutuante em modo_rio_negro). Antes usava capex_*_R_* (raw),
    # subestimando o CAPEX em ~17-19% nas projecoes.
    pot_fv_W = fv.pot_instalada_kWp * 1000.0
    capex_fv = pot_fv_W * p_eco.capex_fv_R_Wp_efetivo if tem_fv else 0.0
    capex_eol = eolica.pot_nominal_kW * p_eco.capex_eolica_R_kW_efetivo if tem_eol else 0.0
    capex_bat = bateria_cap_kWh * p_eco.capex_bateria_R_kWh_efetivo if tem_bat else 0.0
    capex_hid = (hidro.pot_nominal_kW * p_eco.capex_hidro_R_kW_efetivo
                 if (tem_hidro and hidro is not None) else 0.0)
    capex_diesel = (diesel.pot_nominal_kW * p_eco.capex_diesel_R_kW_efetivo
                    if tem_diesel else 0.0)
    capex_total_inicial = (capex_fv + capex_eol + capex_bat
                           + capex_hid + capex_diesel)

    # CAPEX adicional vs baseline diesel puro (= investimento incremental
    # das renovaveis sobre o diesel puro que ja existiria como backup)
    capex_baseline = baseline_diesel["capex_diesel"]
    capex_extra = capex_total_inicial - capex_baseline
    custo_op_diesel_puro_ano = baseline_diesel["custo_op_ano"]

    linhas: List[dict] = []
    vpl_acum = -capex_extra
    co2_acum = 0.0
    co2_acum_baseline = 0.0
    fluxo_acum_nominal = -capex_extra
    payback_simples = None
    payback_descontado = None

    for idx, ano in enumerate(range(1, p_proj.vida_anos + 1)):
        # Preco diesel reajustado
        preco_d = p_eco.preco_diesel_R_L * (1 + p_proj.reajuste_real_diesel_aa) ** (ano - 1)
        tarifa = cenario.tarifa_R_kWh * (1 + p_proj.reajuste_real_tarifa_aa) ** (ano - 1)

        # Custos anuais da configuracao
        om_fv = capex_fv * p_eco.om_fv_pct
        om_eol = capex_eol * p_eco.om_eolica_pct
        om_bat = capex_bat * p_eco.om_bateria_pct
        om_hid = capex_hid * p_eco.om_hidro_pct
        om_diesel = capex_diesel * p_eco.om_diesel_pct + p_eco.om_diesel_R_hora * horas_motor[idx]
        comb = diesel_L[idx] * preco_d
        m_CO2_ton = co2_g_kWh * E_diesel[idx] / 1e6
        m_NOx = nox_g_kWh * E_diesel[idx] / 1000.0
        m_F = fuligem_g_kWh * E_diesel[idx] / 1000.0
        amb = (m_CO2_ton * p_eco.custo_CO2_R_ton
               + m_NOx * p_eco.custo_NOx_R_kg
               + m_F * p_eco.custo_fuligem_R_kg)
        custo_op = om_fv + om_eol + om_bat + om_hid + om_diesel + comb + amb

        # Substituicoes programadas (apenas dentro do horizonte)
        custo_substituicao = 0.0
        if tem_fv and ano == p_proj.ano_substituir_inversor:
            custo_substituicao += capex_fv * p_proj.frac_custo_inversor
        if tem_bat and ano == p_proj.ano_substituir_bateria:
            custo_substituicao += capex_bat
        if tem_eol and ano == p_proj.ano_substituir_eolica:
            custo_substituicao += capex_eol
        if tem_hidro and ano == p_proj.ano_substituir_hidro:
            custo_substituicao += capex_hid

        # Baseline diesel puro do ano (inclui combustivel projetado, O&M e ambiental)
        custo_op_diesel = custo_op_diesel_puro_ano[idx]
        economia_vs_diesel = custo_op_diesel - custo_op

        # Receita de creditos de carbono (mercado regulado/voluntario)
        # CO2 evitado neste ano = baseline_diesel_ton - emissao_propria_ton
        co2_evitado_ano_ton = baseline_diesel["co2_ton_ano"] - m_CO2_ton
        receita_carbono_R = receita_carbono_anual_R(
            co2_evitado_ano_ton, p_proj.preco_credito_carbono_R_ton)

        # Referencia contra rede mantida como informacao secundaria
        custo_rede = cenario.consumo_anual_kWh * tarifa

        # Fluxo liquido incremental (economia vs diesel + receita carbono - substituicoes)
        fluxo_nominal = economia_vs_diesel + receita_carbono_R - custo_substituicao
        fluxo_descontado = fluxo_nominal / (1 + p_eco.taxa_desconto_real) ** ano

        vpl_acum += fluxo_descontado
        fluxo_acum_nominal += fluxo_nominal
        co2_acum += m_CO2_ton
        co2_acum_baseline += baseline_diesel["co2_ton_ano"]

        if payback_simples is None and fluxo_acum_nominal >= 0:
            fluxo_inicio = fluxo_acum_nominal - fluxo_nominal
            frac = -fluxo_inicio / fluxo_nominal if fluxo_nominal > 0 else 0.0
            payback_simples = ano - 1 + frac
        if payback_descontado is None and vpl_acum >= 0:
            vpl_inicio = vpl_acum - fluxo_descontado
            frac = -vpl_inicio / fluxo_descontado if fluxo_descontado > 0 else 0.0
            payback_descontado = ano - 1 + frac

        LCOE_ano = custo_op / cenario.consumo_anual_kWh if cenario.consumo_anual_kWh > 0 else 0.0

        linhas.append({
            "ano": ano,
            "preco_diesel_R_L": preco_d,
            "tarifa_R_kWh": tarifa,
            "consumo_diesel_L": diesel_L[idx],
            "horas_motor": horas_motor[idx],
            "E_fv_kWh": E_fv_util[idx],
            "E_eol_kWh": E_eol_util[idx],
            "E_hid_kWh": E_hid_util[idx],
            "E_bat_kWh": E_bat[idx],
            "E_diesel_kWh": E_diesel[idx],
            "om_fv_R": om_fv,
            "om_eol_R": om_eol,
            "om_bat_R": om_bat,
            "om_hid_R": om_hid,
            "om_diesel_R": om_diesel,
            "combustivel_R": comb,
            "ambiental_R": amb,
            "custo_op_R": custo_op,
            "custo_op_diesel_baseline_R": custo_op_diesel,
            "custo_substituicao_R": custo_substituicao,
            "custo_rede_R": custo_rede,
            "economia_vs_diesel_R": economia_vs_diesel,
            "economia_vs_rede_R": custo_rede - custo_op,
            "receita_carbono_R": receita_carbono_R,
            "co2_evitado_ano_ton": co2_evitado_ano_ton,
            "fluxo_nominal_R": fluxo_nominal,
            "fluxo_descontado_R": fluxo_descontado,
            "vpl_acumulado_R": vpl_acum,
            "fluxo_acum_nominal_R": fluxo_acum_nominal,
            "co2_acumulado_ton": co2_acum,
            "co2_evitado_ton": co2_acum_baseline - co2_acum,
            "LCOE_R_por_kWh": LCOE_ano,
        })

    df = pd.DataFrame(linhas)

    # Indicadores financeiros completos (TIR, IBC, status)
    # Passa confiabilidade do ano 1 (mais representativa do dimensionamento
    # inicial) para que configs com confiab < 99% sejam marcadas Inviavel
    # mesmo se VPL > 0 (caso C11/C12 eolica pura sem atender demanda).
    confiabilidade_ano1 = float(
        getattr(resultados_chave[1], "indice_confiabilidade", 100.0))
    indicadores = calcular_indicadores_completos(
        capex_extra_R=capex_extra,
        fluxos_nominais_anuais=df["fluxo_nominal_R"].tolist(),
        taxa_desconto=p_eco.taxa_desconto_real,
        horizonte_anos=p_proj.vida_anos,
        payback_simples=payback_simples,
        payback_descontado=payback_descontado,
        confiabilidade_pct=confiabilidade_ano1,
        confiabilidade_min_pct=99.0,
    )

    df.attrs["capex_total_inicial"] = capex_total_inicial
    df.attrs["capex_baseline_diesel"] = capex_baseline
    df.attrs["capex_extra_vs_diesel"] = capex_extra
    df.attrs["payback_simples"] = payback_simples
    df.attrs["payback_descontado"] = payback_descontado
    df.attrs["VPL_final"] = vpl_acum
    df.attrs["TIR_aa"] = indicadores.TIR_aa
    df.attrs["IBC"] = indicadores.IBC
    df.attrs["status_financeiro"] = indicadores.status
    df.attrs["receita_carbono_total_R"] = float(df["receita_carbono_R"].sum())
    df.attrs["horizonte_anos"] = p_proj.vida_anos
    df.attrs["configuracao"] = configuracao
    df.attrs["cenario"] = cenario.codigo
    return df


def sumario_projecao(df: pd.DataFrame) -> dict:
    return {
        "cenario": df.attrs.get("cenario"),
        "configuracao": df.attrs.get("configuracao"),
        "horizonte_anos": df.attrs.get("horizonte_anos"),
        "CAPEX_inicial_R": df.attrs.get("capex_total_inicial"),
        "CAPEX_extra_vs_diesel_R": df.attrs.get("capex_extra_vs_diesel"),
        "VPL_horizonte_R": df.attrs.get("VPL_final"),
        "TIR_aa": df.attrs.get("TIR_aa"),
        "IBC": df.attrs.get("IBC"),
        "status_financeiro": df.attrs.get("status_financeiro"),
        "payback_simples_anos": df.attrs.get("payback_simples"),
        "payback_descontado_anos": df.attrs.get("payback_descontado"),
        "LCOE_medio_R_kWh": df["LCOE_R_por_kWh"].mean(),
        "CO2_total_ton": df["co2_acumulado_ton"].iloc[-1],
        "CO2_evitado_ton": df["co2_evitado_ton"].iloc[-1],
        "receita_carbono_total_R": df.attrs.get("receita_carbono_total_R", 0.0),
        "custo_op_total_R": df["custo_op_R"].sum(),
        "economia_vs_diesel_total_R": df["economia_vs_diesel_R"].sum(),
    }


if __name__ == "__main__":
    from cenarios import construir_cenarios
    from despacho import CONFIGURACOES, construir_sistema_padrao
    from meteorologia import gerar_tmy_manaus

    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p_eco = ParametrosExergoEconomicos()
    p_proj = ParametrosProjecao()

    for cod in ["A", "B", "C"]:
        cen = cenarios[cod]
        sys = construir_sistema_padrao(cen, bsfc_g_kWh=218.4)
        print(f"\n=== Cenario {cod} — {cen.nome} ===")
        for cfg in CONFIGURACOES:
            df = projetar_configuracao(cfg, cen, meteo, sys["fv"], sys["eolica"],
                                       sys["bateria"].capacidade_kWh, sys["diesel"],
                                       p_eco, p_proj,
                                       hidro=sys.get("hidro"))
            s = sumario_projecao(df)
            pb = s["payback_simples_anos"]
            pbd = s["payback_descontado_anos"]
            h = s["horizonte_anos"]
            if pb is not None and pbd is not None:
                print(f"  {cfg:30s} VPL{h}a=R${s['VPL_horizonte_R']/1000:7.1f}k | "
                      f"payback={pb:4.1f}a/{pbd:4.1f}a(desc) | "
                      f"CO2ev={s['CO2_evitado_ton']:5.1f}t")
            else:
                print(f"  {cfg:30s} VPL{h}a=R${s['VPL_horizonte_R']/1000:7.1f}k | "
                      f"sem payback    | CO2ev={s['CO2_evitado_ton']:5.1f}t")
