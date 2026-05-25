"""
otimizacao_discreta.py — MILP sazonal com dimensionamento DISCRETO das
4 fontes renovaveis (FV, BAT, EOL, HIDROCINETICA) + diesel.

Variante do MILP sazonal (otimizacao.py) onde as capacidades x_FV, x_BAT,
x_EOL e x_HID nao sao continuas, mas selecionadas dentre um conjunto fixo
de niveis comerciais (e.g., FV em {0, 1, 2, 5, 10} kWp; HID em {0, 1, 2, 3} kW
seguindo o catalogo Smart Free Stream).

Motivacao academica:
  * Modelo continuo (otimizacao.py) eh otimo matematicamente, mas no
    fim o engenheiro precisa comprar produtos comerciais discretos.
  * Modelo discreto reflete realidade de mercado: paineis FV de 540 W,
    bancos de bateria modulares (5/10/15 kWh), turbinas eolicas e
    hidrocineticas com catalogo limitado.
  * Util na banca: "qual a melhor compra REAL, considerando catalogo?".

Formulacao MILP:
  Variaveis:
    x_FV_lv[lv]  in {0,1} para lv in niveis_FV
    x_BAT_lv[lv] in {0,1} para lv in niveis_BAT
    x_EOL_lv[lv] in {0,1} para lv in niveis_EOL
    x_HID_lv[lv] in {0,1} para lv in niveis_HID
    Capacidades continuas (derivadas):
      x_FV  = sum_lv lv * x_FV_lv[lv]
      x_BAT = sum_lv lv * x_BAT_lv[lv]
      x_EOL = sum_lv lv * x_EOL_lv[lv]
      x_HID = sum_lv lv * x_HID_lv[lv]
    + fluxos sazonais E_*_s (como no MILP continuo, incluindo E_hid_s)
    + y_dsl binario

  Restricoes "SOS1" (Selecionar somente UM nivel):
    sum_lv x_FV_lv  = 1   (sempre exatamente um nivel, incluindo 0)
    sum_lv x_BAT_lv = 1
    sum_lv x_EOL_lv = 1

  Demais restricoes (R1-R8) identicas ao MILP continuo.

Resultado: dimensionamento que pode ser comprado diretamente.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from cenarios import Cenario
from exergoeconomia import (ParametrosExergoEconomicos,
                            fator_recuperacao_capital)
from fontes_renovaveis import (BAT_CICLOS_ANO_ESTIMADO, BAT_DOD_MAX,
                               BAT_ETA_ROUND_TRIP, BONUS_PR_FV_PADRAO,
                               BSFC_PADRAO_G_KWH)
from log_util import get_logger
from otimizacao import (CUSTO_PARTIDA_DIESEL_R, HORAS_MIN_DIESEL_SE_USADO,
                         LOAD_FRAC_DIESEL_MIN, N_PARTIDAS_ANO_SE_USADO,
                         _computar_coeficientes, preco_diesel_efetivo_R_L)

log = get_logger(__name__)


# Niveis comerciais default — calibrados para flutuantes pequenos/medios
# (cenarios A/B/C do TCC). Em compra real, ajustar para catalogo do
# fornecedor (TopCon 540W -> incrementos de ~0.5 kWp; LFP 100Ah/48V
# -> incrementos de ~5 kWh; turbinas eolicas verticais 1-3 kW).
NIVEIS_FV_PADRAO_KWP = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
NIVEIS_BAT_PADRAO_KWH = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
NIVEIS_EOL_PADRAO_KW = [0.0, 1.0, 2.0]
# Hidrocinetica: 1 kW por turbina Smart Free Stream
NIVEIS_HID_PADRAO_KW = [0.0, 1.0, 2.0, 3.0]


@dataclass
class ResultadoOtimizacaoDiscreta:
    cenario: str
    horizonte_anos: int
    # Niveis selecionados (1 a 1 do catalogo)
    kWp_FV: float
    kWh_BAT: float
    kW_EOL: float
    kW_HID: float = 0.0
    y_dsl: int = 0
    # Energias anuais
    E_diesel_kWh: float = 0.0
    fracao_renovavel_lp: float = 0.0
    # Custos
    custo_anual_otimo_R: float = 0.0
    CAPEX_otimo_R: float = 0.0
    c_ex_implicito_R_kWh: float = 0.0
    # Status
    status: str = "OK"
    tempo_solver_s: float = 0.0
    niveis_disponiveis: Dict[str, List[float]] = field(default_factory=dict)


def otimizar_discreto_sazonal(
    cen: Cenario,
    meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    niveis_FV_kWp: Optional[List[float]] = None,
    niveis_BAT_kWh: Optional[List[float]] = None,
    niveis_EOL_kW: Optional[List[float]] = None,
    niveis_HID_kW: Optional[List[float]] = None,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    permitir_eolica: bool = False,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    escalacao_diesel_aa: float = 0.02,
) -> ResultadoOtimizacaoDiscreta:
    """Otimiza dimensionamento com niveis discretos comerciais.

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda (A/B/C).
    meteo : pd.DataFrame
        TMY 8760h.
    p_eco : ParametrosExergoEconomicos
        Use modo_rio_negro() em flutuantes.
    niveis_FV_kWp, niveis_BAT_kWh, niveis_EOL_kW : list of float, optional
        Niveis comerciais disponiveis. Se None, usa defaults razoaveis
        para flutuantes pequenos/medios.

    Returns
    -------
    ResultadoOtimizacaoDiscreta
    """
    import time
    t0 = time.time()

    niveis_FV = niveis_FV_kWp or NIVEIS_FV_PADRAO_KWP
    niveis_BAT = niveis_BAT_kWh or NIVEIS_BAT_PADRAO_KWH
    niveis_EOL = niveis_EOL_kW or NIVEIS_EOL_PADRAO_KW
    niveis_HID = niveis_HID_kW or NIVEIS_HID_PADRAO_KW
    if not permitir_eolica:
        niveis_EOL = [0.0]

    n_fv = len(niveis_FV)
    n_bat = len(niveis_BAT)
    n_eol = len(niveis_EOL)
    n_hid = len(niveis_HID)

    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh, bonus_PR_fv=bonus_PR_fv)
    P_dsl_nom = coef.P_diesel_nom_kW
    P_dsl_ref = coef.P_diesel_ref_kW
    consumo_L_por_kWh = coef.consumo_L_por_kWh_diesel

    # --- CRFs ---
    CRF_fv = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(25, horizonte_anos))
    CRF_eol = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    CRF_bat = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(12, horizonte_anos))
    CRF_dsl = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(15, horizonte_anos))

    c_FV_kWp = (CRF_fv + p_eco.om_fv_pct) * p_eco.capex_fv_R_Wp_efetivo * 1000.0
    c_EOL_kW = (CRF_eol + p_eco.om_eolica_pct) * p_eco.capex_eolica_R_kW_efetivo
    c_BAT_kWh = (CRF_bat + p_eco.om_bateria_pct) * p_eco.capex_bateria_R_kWh_efetivo
    CRF_hid = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    c_HID_kW = (CRF_hid + p_eco.om_hidro_pct) * p_eco.capex_hidro_R_kW_efetivo

    capex_diesel = P_dsl_nom * p_eco.capex_diesel_R_kW_efetivo
    anuidade_dsl_fixa = CRF_dsl * capex_diesel + p_eco.om_diesel_pct * capex_diesel
    custo_partidas_se_usado = CUSTO_PARTIDA_DIESEL_R * N_PARTIDAS_ANO_SE_USADO

    preco_d_efetivo = preco_diesel_efetivo_R_L(
        p_eco.preco_diesel_R_L, escalacao_diesel_aa,
        p_eco.taxa_desconto_real, horizonte_anos)
    amb_por_kWh = (co2_g_kWh / 1e6 * p_eco.custo_CO2_R_ton
                   + nox_g_kWh / 1000.0 * p_eco.custo_NOx_R_kg
                   + fuligem_g_kWh / 1000.0 * p_eco.custo_fuligem_R_kg)
    comb_por_kWh = consumo_L_por_kWh * preco_d_efetivo
    om_por_kWh = p_eco.om_diesel_R_hora / P_dsl_ref if P_dsl_ref > 0 else 0.0
    c_dsl_kWh = comb_por_kWh + amb_por_kWh + om_por_kWh

    # --- Indexacao ---
    # x_FV_lv[0..n_fv-1], x_BAT_lv, x_EOL_lv, x_HID_lv, y_dsl, fluxos
    # E_*_umida (6 vars), E_*_seca (6 vars) — incluindo E_hid
    N_BIN_NIVEIS = n_fv + n_bat + n_eol + n_hid
    N_FLUXO_SAZ = 6  # E_fv_dir, E_fv_bat, E_eol, E_hid, E_bat_s, E_dsl
    n_vars = N_BIN_NIVEIS + 1 + 2 * N_FLUXO_SAZ

    log.info("MILP discreto: %d variaveis (%d binarias niveis, %d fluxos)",
             n_vars, N_BIN_NIVEIS + 1, 2 * N_FLUXO_SAZ)

    # Indices
    i_fv = lambda lv: lv  # noqa: E731
    i_bat = lambda lv: n_fv + lv  # noqa: E731
    i_eol = lambda lv: n_fv + n_bat + lv  # noqa: E731
    i_hid = lambda lv: n_fv + n_bat + n_eol + lv  # noqa: E731
    i_y_dsl = N_BIN_NIVEIS
    # Fluxos comecam depois do y_dsl
    BASE_F = N_BIN_NIVEIS + 1
    IDX_FV_DIR, IDX_FV_BAT, IDX_EOL, IDX_HID, IDX_BAT_S, IDX_DSL = 0, 1, 2, 3, 4, 5

    def i_flx(estacao_idx: int, fluxo_idx: int) -> int:
        return BASE_F + estacao_idx * N_FLUXO_SAZ + fluxo_idx

    # Custos objetivo
    c_obj = np.zeros(n_vars)
    # CAPEX anuidade por nivel = c_kW * nivel (anualidade ja embutida)
    for lv in range(n_fv):
        c_obj[i_fv(lv)] = c_FV_kWp * niveis_FV[lv]
    for lv in range(n_bat):
        c_obj[i_bat(lv)] = c_BAT_kWh * niveis_BAT[lv]
    for lv in range(n_eol):
        c_obj[i_eol(lv)] = c_EOL_kW * niveis_EOL[lv]
    for lv in range(n_hid):
        c_obj[i_hid(lv)] = c_HID_kW * niveis_HID[lv]
    c_obj[i_y_dsl] = custo_partidas_se_usado
    # OPEX diesel
    for est_idx in range(2):
        c_obj[i_flx(est_idx, IDX_DSL)] = c_dsl_kWh

    # Restricoes
    rows: List[Tuple[np.ndarray, float, float]] = []

    def add_c(coef_row: np.ndarray, lb: float, ub: float) -> None:
        rows.append((coef_row, lb, ub))

    # SOS1: sum_lv x_FV_lv = 1 (sempre seleciona um nivel)
    row = np.zeros(n_vars)
    for lv in range(n_fv):
        row[i_fv(lv)] = 1.0
    add_c(row, 1.0, 1.0)

    row = np.zeros(n_vars)
    for lv in range(n_bat):
        row[i_bat(lv)] = 1.0
    add_c(row, 1.0, 1.0)

    row = np.zeros(n_vars)
    for lv in range(n_eol):
        row[i_eol(lv)] = 1.0
    add_c(row, 1.0, 1.0)

    # SOS1 hidrocinetica
    row = np.zeros(n_vars)
    for lv in range(n_hid):
        row[i_hid(lv)] = 1.0
    add_c(row, 1.0, 1.0)

    ESTACOES = ["umida", "seca"]
    E_dsl_max = P_dsl_nom * 8760.0
    E_dsl_min = LOAD_FRAC_DIESEL_MIN * P_dsl_nom * HORAS_MIN_DIESEL_SE_USADO

    for est_idx, est in enumerate(ESTACOES):
        i_fvd = i_flx(est_idx, IDX_FV_DIR)
        i_fvb = i_flx(est_idx, IDX_FV_BAT)
        i_eol_f = i_flx(est_idx, IDX_EOL)
        i_hid_f = i_flx(est_idx, IDX_HID)
        i_bat_f = i_flx(est_idx, IDX_BAT_S)
        i_dsl_f = i_flx(est_idx, IDX_DSL)

        Y_fv_se = coef.yield_fv_por_estacao[est]
        Y_eol_se = coef.yield_eol_por_estacao[est]
        Y_hid_se = coef.yield_hid_por_estacao[est]
        frac_eol_util_se = coef.frac_eol_util_por_estacao[est]
        frac_hid_util_se = coef.frac_hid_util_por_estacao[est]
        E_dia_se = coef.E_dia_por_estacao[est]
        E_carga_se = coef.E_carga_por_estacao[est]

        # R1: E_fv_dir + E_fv_bat <= Y_fv * (sum_lv lv*x_FV_lv)
        row = np.zeros(n_vars)
        for lv in range(n_fv):
            row[i_fv(lv)] = Y_fv_se * niveis_FV[lv]
        row[i_fvd] = -1.0
        row[i_fvb] = -1.0
        add_c(row, 0.0, np.inf)

        # R2: E_fv_dir <= E_dia
        row = np.zeros(n_vars)
        row[i_fvd] = -1.0
        add_c(row, -E_dia_se, np.inf)

        # R3: E_eol <= Y_eol * frac * x_EOL
        row = np.zeros(n_vars)
        for lv in range(n_eol):
            row[i_eol(lv)] = Y_eol_se * frac_eol_util_se * niveis_EOL[lv]
        row[i_eol_f] = -1.0
        add_c(row, 0.0, np.inf)

        # R3hid: E_hid <= Y_hid * frac_hid * x_HID
        row = np.zeros(n_vars)
        for lv in range(n_hid):
            row[i_hid(lv)] = Y_hid_se * frac_hid_util_se * niveis_HID[lv]
        row[i_hid_f] = -1.0
        add_c(row, 0.0, np.inf)

        # R4: E_bat <= eta_rt * E_fv_bat
        row = np.zeros(n_vars)
        row[i_fvb] = BAT_ETA_ROUND_TRIP
        row[i_bat_f] = -1.0
        add_c(row, 0.0, np.inf)

        # R6: balanco
        row = np.zeros(n_vars)
        row[i_fvd] = 1.0
        row[i_eol_f] = 1.0
        row[i_hid_f] = 1.0
        row[i_bat_f] = 1.0
        row[i_dsl_f] = 1.0
        add_c(row, E_carga_se, np.inf)

    # R5 anual: sum_e E_bat <= ciclos*DoD*x_BAT
    row = np.zeros(n_vars)
    for lv in range(n_bat):
        row[i_bat(lv)] = BAT_CICLOS_ANO_ESTIMADO * BAT_DOD_MAX * niveis_BAT[lv]
    for est_idx in range(2):
        row[i_flx(est_idx, IDX_BAT_S)] = -1.0
    add_c(row, 0.0, np.inf)

    # R7: sum_s E_dsl <= E_dsl_max * y_dsl
    row = np.zeros(n_vars)
    row[i_y_dsl] = E_dsl_max
    for est_idx in range(2):
        row[i_flx(est_idx, IDX_DSL)] = -1.0
    add_c(row, 0.0, np.inf)

    # R8: sum_s E_dsl >= E_dsl_min * y_dsl
    row = np.zeros(n_vars)
    row[i_y_dsl] = -E_dsl_min
    for est_idx in range(2):
        row[i_flx(est_idx, IDX_DSL)] = 1.0
    add_c(row, 0.0, np.inf)

    A = np.array([r[0] for r in rows])
    lb_c = np.array([r[1] for r in rows])
    ub_c = np.array([r[2] for r in rows])
    constraint = LinearConstraint(A, lb_c, ub_c)

    # Bounds
    lb_v = np.zeros(n_vars)
    ub_v = np.ones(n_vars) * np.inf
    # Binarios todos limitados a [0,1]
    for k in range(N_BIN_NIVEIS):
        ub_v[k] = 1.0
    ub_v[i_y_dsl] = 1.0

    integrality = np.zeros(n_vars)
    for k in range(N_BIN_NIVEIS):
        integrality[k] = 1
    integrality[i_y_dsl] = 1

    log.info("Resolvendo MILP discreto (HiGHS)...")
    res = milp(
        c=c_obj,
        constraints=[constraint],
        bounds=Bounds(lb_v, ub_v),
        integrality=integrality,
        options={"disp": False},
    )
    elapsed = time.time() - t0

    if not res.success:
        log.warning("MILP discreto falhou: %s", res.message)
        return ResultadoOtimizacaoDiscreta(
            cenario=cen.codigo, horizonte_anos=horizonte_anos,
            kWp_FV=0.0, kWh_BAT=0.0, kW_EOL=0.0, kW_HID=0.0, y_dsl=0,
            E_diesel_kWh=0.0, fracao_renovavel_lp=0.0,
            custo_anual_otimo_R=0.0, CAPEX_otimo_R=0.0,
            c_ex_implicito_R_kWh=0.0,
            status=f"FAIL: {res.message}", tempo_solver_s=elapsed,
            niveis_disponiveis={"FV_kWp": niveis_FV, "BAT_kWh": niveis_BAT,
                                "EOL_kW": niveis_EOL, "HID_kW": niveis_HID},
        )

    x = res.x

    # Decodificar niveis selecionados
    def nivel_selecionado(niveis: List[float], i_func) -> float:
        for lv, val_lv in enumerate(niveis):
            if x[i_func(lv)] > 0.5:
                return val_lv
        return 0.0

    kWp_FV = nivel_selecionado(niveis_FV, i_fv)
    kWh_BAT = nivel_selecionado(niveis_BAT, i_bat)
    kW_EOL = nivel_selecionado(niveis_EOL, i_eol)
    kW_HID = nivel_selecionado(niveis_HID, i_hid)
    y_dsl = int(round(float(x[i_y_dsl])))

    e_dsl_total = sum(float(x[i_flx(est, IDX_DSL)]) for est in range(2))
    capex_total = (kWp_FV * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                   + kWh_BAT * p_eco.capex_bateria_R_kWh_efetivo
                   + kW_EOL * p_eco.capex_eolica_R_kW_efetivo
                   + kW_HID * p_eco.capex_hidro_R_kW_efetivo
                   + capex_diesel)
    custo_total = float(res.fun + anuidade_dsl_fixa)
    c_ex = custo_total / cen.consumo_anual_kWh if cen.consumo_anual_kWh > 0 else 0.0
    frac_renov = max(0.0, 1.0 - e_dsl_total / cen.consumo_anual_kWh)

    log.info("MILP discreto OK em %.1fs: FV=%.1f BAT=%.1f HID=%.1f y_dsl=%d c=%.0f R$",
             elapsed, kWp_FV, kWh_BAT, kW_HID, y_dsl, custo_total)

    return ResultadoOtimizacaoDiscreta(
        cenario=cen.codigo, horizonte_anos=horizonte_anos,
        kWp_FV=kWp_FV, kWh_BAT=kWh_BAT, kW_EOL=kW_EOL, kW_HID=kW_HID, y_dsl=y_dsl,
        E_diesel_kWh=e_dsl_total, fracao_renovavel_lp=frac_renov,
        custo_anual_otimo_R=custo_total, CAPEX_otimo_R=capex_total,
        c_ex_implicito_R_kWh=c_ex, status="OK", tempo_solver_s=elapsed,
        niveis_disponiveis={"FV_kWp": niveis_FV, "BAT_kWh": niveis_BAT,
                            "EOL_kW": niveis_EOL, "HID_kW": niveis_HID},
    )


if __name__ == "__main__":
    from cenarios import construir_cenarios
    from meteorologia import gerar_tmy_manaus

    cens = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p_eco = ParametrosExergoEconomicos.modo_rio_negro()

    print("=== MILP DISCRETO (catalogo comercial) ===")
    print(f"Niveis FV (kWp): {NIVEIS_FV_PADRAO_KWP}")
    print(f"Niveis BAT (kWh): {NIVEIS_BAT_PADRAO_KWH}")
    print()
    for cod in ["A", "B", "C"]:
        cen = cens[cod]
        r = otimizar_discreto_sazonal(cen, meteo, p_eco, horizonte_anos=15,
                                        bonus_PR_fv=1.07)
        print(f"Cenario {cod}: FV={r.kWp_FV:5.1f} kWp | BAT={r.kWh_BAT:5.1f} kWh "
              f"| y_dsl={r.y_dsl} | CAPEX R$ {r.CAPEX_otimo_R:,.0f} | "
              f"renov {r.fracao_renovavel_lp*100:.1f}%")
