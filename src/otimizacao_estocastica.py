"""
otimizacao_estocastica.py — MILP estocastico two-stage para dimensionamento
do sistema hibrido (FV + BAT + EOL + HIDROCINETICA + diesel) sob incerteza
meteorologica.

Diferentemente do MILP sazonal deterministico (otimizacao.py), aqui o
dimensionamento e otimizado considerando MULTIPLOS cenarios meteorologicos
com probabilidades associadas, minimizando o custo ESPERADO. As 4 fontes
renovaveis (FV, eolica, hidrocinetica fluvial, bateria LFP) sao variaveis
de decisao do stage 1.

Formulacao two-stage:
  Stage 1 (here-and-now): capacidades x_FV, x_BAT, x_EOL, x_HID e binario
                          y_dsl (decidir ANTES de saber qual cenario)
  Stage 2 (wait-and-see): fluxos E_fv_dir[s,e], E_eol[s,e], E_hid[s,e],
                          ... E_dsl[s,e] (decidir apos revelado o cenario)

Funcao objetivo:
  min  CAPEX_anuidade(x_FV,x_BAT,x_EOL,x_HID) + anuidade_dsl_fixa
       + custo_partida * y_dsl
       + sum_s p(s) * sum_e c_dsl * E_dsl[s,e]

Cada cenario tem seu proprio yield FV (varia com nebulosidade), demanda
(varia com sazonalidade extrema, ex: seca = mais turistas/visitas) e
suas proprias restricoes.

Aplicacao classica em microgrid: planejamento robusto que e otimo NAO
para o cenario medio, mas para o portfolio ponderado dos cenarios
possiveis. Conhecido como Stochastic Programming (Birge & Louveaux,
1997) ou Robust Microgrid Design (Mavrotas et al., 2015).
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


@dataclass
class CenarioMeteo:
    """Define um cenario meteorologico para otimizacao estocastica.

    Os modificadores sao multiplicativos sobre o TMY base de Manaus.
    Por exemplo, ghi_mult=1.10 representa 10% mais radiacao que o ano
    tipico (cenario "seca ensolarada").
    """
    nome: str
    probabilidade: float
    ghi_mult: float = 1.0       # multiplica GHI horario
    demanda_mult: float = 1.0   # multiplica carga horaria
    vento_mult: float = 1.0     # multiplica velocidade do vento


def cenarios_meteo_default() -> List[CenarioMeteo]:
    """4 cenarios meteorologicos padroes para o Rio Negro/Manaus.

    Calibrados sobre o TMY base. Probabilidades baseadas em frequencia
    historica de anos enquadrados em cada categoria pelo INMET-AM:
      * normal: 40% — clima medio
      * umido extremo: 20% — La Nina, enchentes severas (GHI -15%)
      * seco extremo:  30% — El Nino, estiagem (GHI +10%, demanda +10%
                                                p/ refrigeracao)
      * misto:         10% — anos atipicos com transicao abrupta

    Total prob = 1.0.
    """
    return [
        CenarioMeteo("normal",         0.40, ghi_mult=1.00, demanda_mult=1.00),
        CenarioMeteo("umido_extremo",  0.20, ghi_mult=0.85, demanda_mult=0.95),
        CenarioMeteo("seco_extremo",   0.30, ghi_mult=1.10, demanda_mult=1.10),
        CenarioMeteo("misto",          0.10, ghi_mult=0.95, demanda_mult=1.05),
    ]


@dataclass
class ResultadoOtimizacaoEstocastica:
    """Resultado da otimizacao estocastica."""
    cenario_demanda: str
    horizonte_anos: int
    # Capacidades (decisao 1st-stage — comum a todos cenarios)
    kWp_FV: float
    kWh_BAT: float
    kW_EOL: float
    kW_HID: float = 0.0
    y_dsl: int = 0
    # Custos
    custo_esperado_R_ano: float = 0.0
    CAPEX_otimo_R: float = 0.0
    custo_capex_anuidade_R: float = 0.0
    custo_partida_R: float = 0.0
    # Por cenario (2nd-stage)
    custo_por_cenario_R: Dict[str, float] = field(default_factory=dict)
    E_diesel_por_cenario_kWh: Dict[str, float] = field(default_factory=dict)
    fracao_renovavel_por_cenario: Dict[str, float] = field(default_factory=dict)
    # Status
    status: str = "OK"
    tempo_solver_s: float = 0.0
    n_cenarios: int = 0


def _validar_probabilidades(cenarios: List[CenarioMeteo]) -> None:
    soma = sum(c.probabilidade for c in cenarios)
    if not (0.99 <= soma <= 1.01):
        raise ValueError(
            f"Probabilidades dos cenarios devem somar 1.0, atual={soma:.4f}")
    for c in cenarios:
        if c.probabilidade < 0:
            raise ValueError(f"Probabilidade negativa em {c.nome}")


def _modificar_meteo(meteo_base: pd.DataFrame,
                     cen_meteo: CenarioMeteo) -> pd.DataFrame:
    """Aplica modificadores do cenario sobre o TMY base."""
    meteo = meteo_base.copy()
    meteo["GHI_W_m2"] = meteo["GHI_W_m2"] * cen_meteo.ghi_mult
    meteo["v_vento_10m_ms"] = meteo["v_vento_10m_ms"] * cen_meteo.vento_mult
    # demanda eh aplicada no cenario, nao na meteo
    return meteo


def _aplicar_demanda_mult(cen: Cenario, mult: float) -> Cenario:
    """Cria copia do cenario com carga horaria multiplicada.

    consumo_anual_kWh e property derivada de carga_kW_horaria — atualiza
    automaticamente.
    """
    import copy
    cen_copy = copy.copy(cen)
    cen_copy.carga_kW_horaria = cen.carga_kW_horaria * mult
    return cen_copy


def otimizar_estocastico_sazonal(
    cen: Cenario,
    meteo_base: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    cenarios_meteo: Optional[List[CenarioMeteo]] = None,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    permitir_eolica: bool = False,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    escalacao_diesel_aa: float = 0.02,
) -> ResultadoOtimizacaoEstocastica:
    """Resolve MILP estocastico sazonal (two-stage stochastic programming).

    Capacidades sao otimizadas considerando o custo esperado sobre
    todos cenarios meteorologicos ponderados pelas suas probabilidades.

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda base (A/B/C).
    meteo_base : pd.DataFrame
        TMY base. Sera modificado por cada cenario meteo.
    p_eco : ParametrosExergoEconomicos
        Use modo_rio_negro() para flutuantes amazonicos.
    cenarios_meteo : list of CenarioMeteo, optional
        Se None, usa cenarios_meteo_default().

    Returns
    -------
    ResultadoOtimizacaoEstocastica
    """
    import time
    t0 = time.time()

    cenarios_meteo = cenarios_meteo or cenarios_meteo_default()
    _validar_probabilidades(cenarios_meteo)
    n_cen = len(cenarios_meteo)

    # Pre-computar coeficientes por cenario
    coefs_por_cen: Dict[str, "object"] = {}
    for cm in cenarios_meteo:
        meteo_s = _modificar_meteo(meteo_base, cm)
        cen_s = _aplicar_demanda_mult(cen, cm.demanda_mult)
        coefs_por_cen[cm.nome] = _computar_coeficientes(
            cen_s, meteo_s, bsfc_g_kWh, bonus_PR_fv=bonus_PR_fv)

    # Pegar coeficientes do cenario "normal" (ou primeiro) para parametros
    # comuns (P_dsl_nom, consumo_L_por_kWh — comuns ao motor)
    coef_ref = next(iter(coefs_por_cen.values()))
    P_dsl_nom = coef_ref.P_diesel_nom_kW
    P_dsl_ref = coef_ref.P_diesel_ref_kW
    consumo_L_por_kWh = coef_ref.consumo_L_por_kWh_diesel

    # --- CRFs e custos por unidade de capacidade ---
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

    # --- Custo diesel por kWh (igual ao MILP determinístico) ---
    preco_d_efetivo = preco_diesel_efetivo_R_L(
        p_eco.preco_diesel_R_L, escalacao_diesel_aa,
        p_eco.taxa_desconto_real, horizonte_anos)
    amb_por_kWh = (co2_g_kWh / 1e6 * p_eco.custo_CO2_R_ton
                   + nox_g_kWh / 1000.0 * p_eco.custo_NOx_R_kg
                   + fuligem_g_kWh / 1000.0 * p_eco.custo_fuligem_R_kg)
    comb_por_kWh = consumo_L_por_kWh * preco_d_efetivo
    om_por_kWh = p_eco.om_diesel_R_hora / P_dsl_ref if P_dsl_ref > 0 else 0.0
    c_dsl_kWh = comb_por_kWh + amb_por_kWh + om_por_kWh

    # --- Indexacao de variaveis ---
    # [0] x_FV, [1] x_BAT, [2] x_EOL, [3] x_HID, [4] y_dsl
    # Para cada cenario s_idx e estacao e_idx, 6 fluxos:
    #   idx = 5 + (s_idx * 2 + e_idx) * 6 + fluxo_idx
    # fluxo_idx: 0=E_fv_dir, 1=E_fv_bat, 2=E_eol, 3=E_hid, 4=E_bat_s, 5=E_dsl
    N_FLUXO = 6
    N_EST = 2  # umida, seca
    N_CAPS = 4  # x_FV, x_BAT, x_EOL, x_HID
    n_vars = N_CAPS + 1 + n_cen * N_EST * N_FLUXO  # +1 para y_dsl
    log.info("MILP estocastico: %d cenarios, %d variaveis", n_cen, n_vars)

    IDX_X_FV, IDX_X_BAT, IDX_X_EOL, IDX_X_HID, IDX_Y_DSL = 0, 1, 2, 3, 4

    def idx_fluxo(s_idx: int, e_idx: int, fluxo_idx: int) -> int:
        return 5 + (s_idx * N_EST + e_idx) * N_FLUXO + fluxo_idx

    IDX_FV_DIR, IDX_FV_BAT, IDX_EOL, IDX_HID, IDX_BAT_S, IDX_DSL = 0, 1, 2, 3, 4, 5
    ESTACOES = ["umida", "seca"]

    # --- Vetor de custos da funcao objetivo ---
    c = np.zeros(n_vars)
    c[IDX_X_FV] = c_FV_kWp
    c[IDX_X_BAT] = c_BAT_kWh
    c[IDX_X_EOL] = c_EOL_kW
    c[IDX_X_HID] = c_HID_kW
    c[IDX_Y_DSL] = custo_partidas_se_usado  # custo fixo se y_dsl=1
    for s_idx, cm in enumerate(cenarios_meteo):
        for e_idx in range(N_EST):
            # E_dsl[s,e] pagamento * probabilidade do cenario
            c[idx_fluxo(s_idx, e_idx, IDX_DSL)] = cm.probabilidade * c_dsl_kWh

    # --- Restricoes ---
    restricoes: List[Tuple[List[float], float, float]] = []
    # cada tupla: (coefs_row, lb, ub)

    def add_constraint(coefs: np.ndarray, lb: float, ub: float) -> None:
        restricoes.append((coefs, lb, ub))

    # Limites grandes para variaveis (P_dsl_max, capacidade absurda)
    E_dsl_max = P_dsl_nom * 8760.0
    E_dsl_min = LOAD_FRAC_DIESEL_MIN * P_dsl_nom * HORAS_MIN_DIESEL_SE_USADO

    for s_idx, cm in enumerate(cenarios_meteo):
        coef = coefs_por_cen[cm.nome]
        for e_idx, est in enumerate(ESTACOES):
            i_fvd = idx_fluxo(s_idx, e_idx, IDX_FV_DIR)
            i_fvb = idx_fluxo(s_idx, e_idx, IDX_FV_BAT)
            i_eol = idx_fluxo(s_idx, e_idx, IDX_EOL)
            i_hid = idx_fluxo(s_idx, e_idx, IDX_HID)
            i_bat = idx_fluxo(s_idx, e_idx, IDX_BAT_S)
            i_dsl = idx_fluxo(s_idx, e_idx, IDX_DSL)

            Y_fv_se = coef.yield_fv_por_estacao[est]
            Y_eol_se = coef.yield_eol_por_estacao[est]
            Y_hid_se = coef.yield_hid_por_estacao[est]
            frac_eol_util_se = coef.frac_eol_util_por_estacao[est]
            frac_hid_util_se = coef.frac_hid_util_por_estacao[est]
            E_dia_se = coef.E_dia_por_estacao[est]
            E_carga_se = coef.E_carga_por_estacao[est]

            # R1: E_fv_dir + E_fv_bat <= Y_fv * x_FV
            row = np.zeros(n_vars)
            row[IDX_X_FV] = Y_fv_se
            row[i_fvd] = -1.0
            row[i_fvb] = -1.0
            add_constraint(row, 0.0, np.inf)

            # R2: E_fv_dir <= E_dia
            row = np.zeros(n_vars)
            row[i_fvd] = -1.0
            add_constraint(row, -E_dia_se, np.inf)

            # R3: E_eol <= Y_eol * frac_eol_util * x_EOL
            row = np.zeros(n_vars)
            row[IDX_X_EOL] = Y_eol_se * frac_eol_util_se
            row[i_eol] = -1.0
            add_constraint(row, 0.0, np.inf)

            # R3hid: E_hid <= Y_hid * frac_hid_util * x_HID
            row = np.zeros(n_vars)
            row[IDX_X_HID] = Y_hid_se * frac_hid_util_se
            row[i_hid] = -1.0
            add_constraint(row, 0.0, np.inf)

            # R4: E_bat_s <= eta_rt * E_fv_bat
            row = np.zeros(n_vars)
            row[i_fvb] = BAT_ETA_ROUND_TRIP
            row[i_bat] = -1.0
            add_constraint(row, 0.0, np.inf)

            # R6: E_fv_dir + E_eol + E_hid + E_bat + E_dsl >= E_carga (balanco)
            row = np.zeros(n_vars)
            row[i_fvd] = 1.0
            row[i_eol] = 1.0
            row[i_hid] = 1.0
            row[i_bat] = 1.0
            row[i_dsl] = 1.0
            add_constraint(row, E_carga_se, np.inf)

        # R5 (anual por cenario): sum_e E_bat[s,e] <= ciclos_total * DoD * x_BAT
        row = np.zeros(n_vars)
        row[IDX_X_BAT] = BAT_CICLOS_ANO_ESTIMADO * BAT_DOD_MAX
        for e_idx in range(N_EST):
            row[idx_fluxo(s_idx, e_idx, IDX_BAT_S)] = -1.0
        add_constraint(row, 0.0, np.inf)

        # R7: sum_e E_dsl[s,e] <= E_dsl_max * y_dsl
        row = np.zeros(n_vars)
        row[IDX_Y_DSL] = E_dsl_max
        for e_idx in range(N_EST):
            row[idx_fluxo(s_idx, e_idx, IDX_DSL)] = -1.0
        add_constraint(row, 0.0, np.inf)

        # R8: sum_e E_dsl[s,e] >= E_dsl_min * y_dsl  (se y=1, opera no minimo)
        row = np.zeros(n_vars)
        row[IDX_Y_DSL] = -E_dsl_min
        for e_idx in range(N_EST):
            row[idx_fluxo(s_idx, e_idx, IDX_DSL)] = 1.0
        add_constraint(row, 0.0, np.inf)

    # Construir matriz para scipy.milp
    A = np.array([r[0] for r in restricoes])
    lb_c = np.array([r[1] for r in restricoes])
    ub_c = np.array([r[2] for r in restricoes])
    linear_constraint = LinearConstraint(A, lb_c, ub_c)

    # Bounds das variaveis
    lb_v = np.zeros(n_vars)
    ub_v = np.full(n_vars, np.inf)
    ub_v[IDX_X_FV] = cen.pot_fv_max_kWp
    ub_v[IDX_X_BAT] = max(10.0 * cen.consumo_anual_kWh / 8760, cen.consumo_anual_kWh * 0.5)
    ub_v[IDX_X_EOL] = 5.0 if permitir_eolica else 0.0
    ub_v[IDX_X_HID] = max(cen.pico_kW * 1.5, 5.0)
    ub_v[IDX_Y_DSL] = 1.0  # y_dsl binario

    integrality = np.zeros(n_vars)
    integrality[IDX_Y_DSL] = 1  # y_dsl

    log.info("Resolvendo MILP estocastico (HiGHS)...")
    res = milp(
        c=c,
        constraints=[linear_constraint],
        bounds=Bounds(lb_v, ub_v),
        integrality=integrality,
        options={"disp": False},
    )
    elapsed = time.time() - t0

    if not res.success:
        log.warning("MILP estocastico falhou: %s", res.message)
        return ResultadoOtimizacaoEstocastica(
            cenario_demanda=cen.codigo, horizonte_anos=horizonte_anos,
            kWp_FV=0.0, kWh_BAT=0.0, kW_EOL=0.0, y_dsl=0,
            custo_esperado_R_ano=0.0, CAPEX_otimo_R=0.0,
            custo_capex_anuidade_R=0.0, custo_partida_R=0.0,
            status=f"FAIL: {res.message}", tempo_solver_s=elapsed,
            n_cenarios=n_cen,
        )

    x = res.x
    x_fv = float(x[IDX_X_FV])
    x_bat = float(x[IDX_X_BAT])
    x_eol = float(x[IDX_X_EOL])
    x_hid = float(x[IDX_X_HID])
    y_dsl = int(round(float(x[IDX_Y_DSL])))

    # Custos por cenario (2nd-stage)
    custo_por_cen: Dict[str, float] = {}
    e_dsl_por_cen: Dict[str, float] = {}
    frac_renov_por_cen: Dict[str, float] = {}
    for s_idx, cm in enumerate(cenarios_meteo):
        e_dsl_s = sum(float(x[idx_fluxo(s_idx, e_idx, IDX_DSL)])
                      for e_idx in range(N_EST))
        custo_op_s = e_dsl_s * c_dsl_kWh
        custo_por_cen[cm.nome] = custo_op_s
        e_dsl_por_cen[cm.nome] = e_dsl_s
        coef = coefs_por_cen[cm.nome]
        E_carga_s = sum(coef.E_carga_por_estacao.values())
        frac_renov_por_cen[cm.nome] = max(0.0, 1.0 - e_dsl_s / E_carga_s)

    capex_total = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                   + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                   + x_eol * p_eco.capex_eolica_R_kW_efetivo
                   + x_hid * p_eco.capex_hidro_R_kW_efetivo
                   + capex_diesel)
    custo_capex_anuidade = (c_FV_kWp * x_fv + c_BAT_kWh * x_bat
                             + c_EOL_kW * x_eol + c_HID_kW * x_hid
                             + anuidade_dsl_fixa)
    custo_partida_R = custo_partidas_se_usado * y_dsl
    custo_total = float(res.fun + anuidade_dsl_fixa)

    log.info("MILP estocastico OK em %.1fs: FV=%.2fkWp BAT=%.2fkWh HID=%.2fkW "
             "y_dsl=%d custo_esp=%.0f R$/ano",
             elapsed, x_fv, x_bat, x_hid, y_dsl, custo_total)

    return ResultadoOtimizacaoEstocastica(
        cenario_demanda=cen.codigo, horizonte_anos=horizonte_anos,
        kWp_FV=x_fv, kWh_BAT=x_bat, kW_EOL=x_eol, kW_HID=x_hid, y_dsl=y_dsl,
        custo_esperado_R_ano=custo_total,
        CAPEX_otimo_R=capex_total,
        custo_capex_anuidade_R=custo_capex_anuidade,
        custo_partida_R=custo_partida_R,
        custo_por_cenario_R=custo_por_cen,
        E_diesel_por_cenario_kWh=e_dsl_por_cen,
        fracao_renovavel_por_cenario=frac_renov_por_cen,
        status="OK", tempo_solver_s=elapsed,
        n_cenarios=n_cen,
    )


if __name__ == "__main__":
    from cenarios import construir_cenarios
    from meteorologia import gerar_tmy_manaus

    cens = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p_eco = ParametrosExergoEconomicos.modo_rio_negro()

    print("=== MILP ESTOCASTICO SAZONAL ===")
    print(f"Cenarios meteo: {[c.nome for c in cenarios_meteo_default()]}")
    print(f"Probabilidades: {[c.probabilidade for c in cenarios_meteo_default()]}")
    print()
    for cod in ["A", "B", "C"]:
        cen = cens[cod]
        print(f"=== Cenario demanda {cod} ===")
        r = otimizar_estocastico_sazonal(
            cen, meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07)
        print(f"  Status: {r.status} ({r.tempo_solver_s:.1f}s)")
        print(f"  FV={r.kWp_FV:.2f} kWp | BAT={r.kWh_BAT:.2f} kWh | y_dsl={r.y_dsl}")
        print(f"  CAPEX: R$ {r.CAPEX_otimo_R:,.0f}")
        print(f"  Custo esperado: R$ {r.custo_esperado_R_ano:,.0f}/ano")
        print("  E_diesel por cenario (kWh):")
        for k, v in r.E_diesel_por_cenario_kWh.items():
            print(f"     {k}: {v:.0f} kWh -> renov {r.fracao_renovavel_por_cenario[k]*100:.1f}%")
