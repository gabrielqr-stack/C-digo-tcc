"""
milp_por_topologia.py — Avaliacao rigorosa das 30 topologias do catalogo
via MILP integrado restrito.

Para cada uma das 30 configuracoes do catalogo (C1 a C30), executa o MILP
integrado restringindo a presenca/ausencia de cada tecnologia conforme a
topologia. As capacidades das tecnologias presentes sao OTIMIZADAS para
aquela topologia especifica, em vez de fixadas heuristicamente. As metricas
de saida (CAPEX, LCOE, c_ex, fracao renovavel, etc.) sao entao comparaveis
"ponta a ponta" entre as 30 topologias e a solucao otima livre do MILP.

Diferenca em relacao a analise heuristica de despacho.construir_sistema_padrao:
  - despacho.py: capacidades fixas heuristicas (FV = area max, BAT = 4x
    demanda media, etc.) + despacho por regras de prioridade.
  - este modulo: capacidades OTIMAS para cada topologia + despacho otimizado
    via MILP (com unit commitment e cenarios estocasticos).

Saida: DataFrame com 90 linhas (30 configs x 3 cenarios) salvo em
       outputs/tabelas/tabela_30_topologias_milp.csv.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from cenarios import Cenario
from configuracoes import CATALOGO, ConfiguracaoSistema, get as get_config
from despacho import simular_despacho
from exergoeconomia import ParametrosExergoEconomicos
from fontes_renovaveis import (ModeloBateria, ModeloEolico,
                                ModeloFotovoltaico, ModeloGeradorDiesel,
                                ModeloHidrocinetica)
from otimizacao_integrada import (BSFC_PADRAO_G_KWH, BONUS_PR_FV_PADRAO,
                                   ResultadoIntegrado, otimizar_integrado)


def otimizar_por_topologia(
    codigo_config: str,
    cen: Cenario,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    time_limit: float = 60.0,
    verbose: bool = False,
) -> ResultadoIntegrado:
    """Otimiza o MILP integrado RESTRITO a uma topologia especifica do catalogo.

    Parameters
    ----------
    codigo_config : str
        Codigo C1..C30 do catalogo (ver configuracoes.py).
    cen, p_eco, horizonte_anos, bsfc_g_kWh, co2_g_kWh, bonus_PR_fv : ...
        Mesmos parametros de otimizar_integrado.
    time_limit : float, default 60.0
        Limite reduzido (configs simples nao precisam de 300s).

    Returns
    -------
    ResultadoIntegrado
        Resultado do MILP restrito. Pode ter status FAIL para topologias
        infisicas (e.g., so bateria sem fonte de geracao).
    """
    config: ConfiguracaoSistema = get_config(codigo_config)

    # Configuracoes COM diesel: usa filosofia v5 padrao (reserva firme + minimizar combustivel)
    # Configuracoes SEM diesel: desabilita motor e R8b, minimiza custo total
    if config.tem_diesel:
        motor_obrigatorio = True
        diesel_min_frac_demanda = 0.125
        minimizar_combustivel = True
    else:
        motor_obrigatorio = False
        diesel_min_frac_demanda = 0.0
        minimizar_combustivel = False  # objetivo eh custo total (CAPEX + ENS)

    res = otimizar_integrado(
        cen=cen,
        p_eco=p_eco,
        horizonte_anos=horizonte_anos,
        bsfc_g_kWh=bsfc_g_kWh,
        co2_g_kWh=co2_g_kWh,
        bonus_PR_fv=bonus_PR_fv,
        permitir_fv=config.tem_fv,
        permitir_bateria=config.tem_bateria,
        permitir_eolica=config.tem_eolica,
        permitir_hidrocinetica=config.tem_hidro,
        permitir_diesel=config.tem_diesel,
        motor_obrigatorio=motor_obrigatorio,
        diesel_min_frac_demanda=diesel_min_frac_demanda,
        minimizar_combustivel=minimizar_combustivel,
        time_limit=time_limit,
        verbose=verbose,
    )

    # Anexa o codigo da topologia avaliada
    res.config_equivalente = codigo_config
    return res


def validar_topologia_horaria(
    res_milp: ResultadoIntegrado,
    cen: Cenario,
    meteo: pd.DataFrame,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    temperatura_bat_C: float = 27.3,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
) -> dict:
    """Valida as capacidades otimas do MILP por topologia contra o TMY horario.

    Constroi instancias dos modelos das fontes com as capacidades otimizadas
    pelo MILP e executa o despacho horario 8.760h. Retorna metricas reais:
    confiabilidade, ENS, fracao renovavel, horas de motor, consumo de diesel.
    """
    fv = ModeloFotovoltaico(pot_instalada_kWp=max(res_milp.kWp_FV, 0.001),
                             bonus_PR=bonus_PR_fv)
    eolica = ModeloEolico(
        pot_nominal_kW=max(res_milp.kW_EOL, 0.001),
        altura_hub_m=cen.altura_hub_eolico_m)
    bat_cap = max(res_milp.kWh_BAT, 0.001)
    bateria = ModeloBateria(capacidade_kWh=bat_cap,
                             temperatura_media_C=temperatura_bat_C)
    hid_pot = max(res_milp.kW_HID, 0.001)
    hidro = ModeloHidrocinetica(pot_nominal_kW=hid_pot)
    dsl_pot = max(res_milp.kW_DSL, 0.001)
    diesel = ModeloGeradorDiesel(pot_nominal_kW=dsl_pot,
                                  BSFC_g_kWh=bsfc_g_kWh)
    # codigo_config sera anexado em res_milp.config_equivalente
    cod = res_milp.config_equivalente
    r = simular_despacho(cod, cen, meteo, fv, eolica, bateria, diesel,
                         ano_operacao=1, hidro=hidro)
    return {
        "confiabilidade_pct_horaria": r.indice_confiabilidade,
        "deficit_anual_kWh_horaria": r.deficit_total_kWh,
        "fracao_renovavel_horaria": r.fracao_renovavel,
        "horas_diesel_horaria": r.horas_motor_ligado,
        "consumo_diesel_L_horaria": r.consumo_diesel_L_ano,
        "energia_diesel_kWh_horaria": r.energia_diesel_kWh,
    }


def comparar_30_topologias(
    cenarios: dict[str, Cenario],
    p_eco: ParametrosExergoEconomicos,
    meteo: pd.DataFrame,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    temperatura_bat_C: float = 27.3,
    time_limit: float = 60.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """Roda o MILP restrito para todas as 30 topologias e todos os cenarios.

    Returns
    -------
    pd.DataFrame
        Tabela com ate 90 linhas (30 configs x 3 cenarios) e colunas com
        as principais metricas: capacidades otimizadas, CAPEX, LCOE,
        c_ex, fracao renovavel, ENS, status.
    """
    linhas: list[dict] = []
    total = len(CATALOGO) * len(cenarios)
    contador = 0

    for cen_codigo, cen in cenarios.items():
        for config in CATALOGO:
            contador += 1
            if verbose:
                print(f"[{contador}/{total}] Cenario {cen_codigo}, "
                      f"config {config.codigo} ({config.nome})...", end=" ")
            res = otimizar_por_topologia(
                config.codigo, cen, p_eco,
                horizonte_anos=horizonte_anos,
                bsfc_g_kWh=bsfc_g_kWh,
                co2_g_kWh=co2_g_kWh,
                bonus_PR_fv=bonus_PR_fv,
                time_limit=time_limit,
                verbose=False,
            )

            linha = {
                "cenario": cen_codigo,
                "codigo_config": config.codigo,
                "configuracao": config.nome,
                "familia": config.familia,
                "status_milp": res.status,
                "kWp_FV": res.kWp_FV,
                "kWh_BAT": res.kWh_BAT,
                "kW_EOL": res.kW_EOL,
                "kW_HID": res.kW_HID,
                "kW_DSL": res.kW_DSL,
                "CAPEX_R": res.capex_total_R,
                "LCOE_R_kWh_milp": res.LCOE_R_kWh,
                "fracao_renovavel_milp": res.fracao_renovavel_energia,
                "horas_diesel_milp": res.horas_diesel_esperadas,
                "litros_diesel_milp": res.litros_diesel_esperados,
                "ENS_milp": res.ENS_kWh_esperado,
                "diesel_instalado": res.diesel_instalado_bool,
                "diesel_usado": res.diesel_usado_bool,
            }

            # Validacao horaria 8760h com as capacidades otimas do MILP
            if "FAIL" not in str(res.status):
                try:
                    val = validar_topologia_horaria(
                        res, cen, meteo,
                        bonus_PR_fv=bonus_PR_fv,
                        temperatura_bat_C=temperatura_bat_C,
                        bsfc_g_kWh=bsfc_g_kWh,
                    )
                    linha.update(val)
                    linha["viavel_horaria"] = val["confiabilidade_pct_horaria"] >= 99.0
                except Exception as exc:
                    linha["confiabilidade_pct_horaria"] = None
                    linha["viavel_horaria"] = False
                    linha["erro_validacao"] = str(exc)[:80]
            else:
                linha["confiabilidade_pct_horaria"] = None
                linha["viavel_horaria"] = False

            linhas.append(linha)

            if verbose:
                if "FAIL" in str(res.status):
                    print(f"  FAIL ({res.status})")
                else:
                    conf = linha.get("confiabilidade_pct_horaria") or 0.0
                    viavel = "viavel" if linha.get("viavel_horaria") else "INVIAVEL"
                    print(f"  CAPEX={res.capex_total_R/1000:.1f}k, "
                          f"LCOE={res.LCOE_R_kWh:.3f}, "
                          f"renov_milp={res.fracao_renovavel_energia*100:.1f}%, "
                          f"conf_tmy={conf:.1f}% [{viavel}]")

    df = pd.DataFrame(linhas)
    return df


if __name__ == "__main__":
    from pathlib import Path

    from cenarios import construir_cenarios
    from exergoeconomia import ParametrosExergoEconomicos
    from meteorologia import gerar_tmy_manaus

    cenarios = construir_cenarios()
    p_eco = ParametrosExergoEconomicos.modo_rio_negro()
    meteo = gerar_tmy_manaus()

    print(f"\nIniciando MILP por topologia + validacao horaria")
    print(f"(30 configs x 3 cenarios = 90 execucoes, ~5-15 minutos).\n")

    df = comparar_30_topologias(cenarios, p_eco, meteo, verbose=True)

    out_dir = Path(__file__).parent.parent / "outputs" / "tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tabela_30_topologias_milp.csv"
    df.to_csv(out_path, index=False)
    print(f"\nResultados salvos em: {out_path}")
    print(f"Total de linhas: {len(df)}")
    print(f"MILP OK: {(~df['status_milp'].astype(str).str.startswith('FAIL')).sum()}")
    print(f"MILP FAIL: {df['status_milp'].astype(str).str.startswith('FAIL').sum()}")
    print(f"Viaveis (conf >= 99%): {df['viavel_horaria'].fillna(False).sum()}")
    print(f"Inviaveis: {(~df['viavel_horaria'].fillna(False)).sum()}")
