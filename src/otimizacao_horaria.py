"""
otimizacao_horaria.py - LP horario 8760h (gold standard).

Formulacao LP horaria completa com SoC dinamico e 4 fontes (FV, EOL,
BAT, hidrocinetica):

  Variaveis (4 + 7*8760 = 61.324 continuas):
    Capacidades (4): x_FV (kWp), x_BAT (kWh), x_EOL (kW), x_HID (kW)
    Por hora h em [0, 8759]:
      E_fv_uso[h]   (kWh) : FV utilizado (direto + para bateria)
      E_dsl[h]      (kWh) : diesel
      Q_carga[h]    (kWh) : energia entregue para carregar bateria
      Q_desc[h]     (kWh) : energia retirada da bateria
      SoC[h]        (kWh) : estado de carga ao inicio da hora h
      ENS[h]        (kWh) : Energy Not Served (deficit horario)
      E_hid[h]      (kWh) : hidrocinetica utilizada

  Objetivo (anual):
    anuidade_FV*x_FV + anuidade_BAT*x_BAT + anuidade_EOL*x_EOL
    + anuidade_HID*x_HID
    + sum_h c_dsl_kWh * E_dsl[h]
    + sum_h penalidade_ens * ENS[h]
    + anuidade_dsl_fixa

  Restricoes (8 por hora = 70.080):
    R1[h]:  E_fv_uso[h] <= Y_fv_horario[h] * x_FV  (geracao FV disponivel)
    R2[h]:  E_dsl[h] <= P_dsl_nom                   (capacidade do gerador)
    R3[h]:  Q_carga[h] <= C_rate * x_BAT            (potencia maxima carga)
    R4[h]:  Q_desc[h]  <= C_rate * x_BAT            (potencia maxima desc)
    R5[h]:  SoC[h] >= (1 - DoD) * x_BAT             (limite inferior SoC)
    R6[h]:  SoC[h] <= x_BAT                         (limite superior SoC)
    R_HID[h]: E_hid[h] <= Y_hid_horario[h] * x_HID  (hidrocinetica disp.)
    R8[h]:  E_fv_uso[h] + E_hid[h] - Q_carga[h] + Q_desc[h]
            + E_dsl[h] + ENS[h] >= carga[h]         (balanco horario)
    R7[h]:  SoC[h+1] - SoC[h] - eta_sqrt*Q_carga[h] + Q_desc[h]/eta_sqrt = 0
            (dinamica de carga/descarga — equality)
    R9:     SoC[8760] = SoC[0]                      (ciclo anual fechado)

Tamanho do problema:
  Variaveis: 4 + 7 * 8760 = 61.324
  Restricoes: 8 * 8760 + 8760 (R7) + 1 (R9) ~ 78.841

HiGHS resolve em ~8-15s.

NOTA: Esta formulacao NAO inclui binarios (y_dsl, carga minima) — apenas
LP continuo. Aproximacao: diesel pode operar em qualquer carga >= 0
(em vez de >= 0.3*P_nom). Em pratica o LP tipicamente nao usa diesel
quando FV+BAT e otimo, entao essa simplificacao raramente importa.
Para incluir min-load corretamente, usar MILP com 8760 binarios
(escala computacional 100x maior — fora do escopo).

NOTA HIDROCINETICA: o LP horario com SoC dinamico tipicamente escolhe
x_HID = 0 mesmo no Rio Negro, porque o custo por kWh gerado da hidro-
cinetica (R$ 0,94/kWh a CAPEX 25 kR$/kW) e ~3x maior que o do FV
(R$ 0,30/kWh). Com bateria de C_rate 0,5, o arbitragem temporal FV+BAT
substitui economicamente a geracao 24h da hidro. O MILP sazonal escolhe
HID > 0 porque seu fator de auto-consumo direto (frac_hid_util) nao
captura esse acoplamento intra-dia. CAPEX da hidro precisaria cair ~3x
para empatar com FV+BAT no entregamento noturno.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, lil_matrix

from cenarios import Cenario
from exergoeconomia import ParametrosExergoEconomicos, fator_recuperacao_capital
from fontes_renovaveis import (BAT_DOD_MAX, BAT_ETA_ROUND_TRIP,
                                BONUS_PR_FV_PADRAO, BSFC_PADRAO_G_KWH,
                                ModeloEolico, ModeloFotovoltaico,
                                ModeloGeradorDiesel, ModeloHidrocinetica)
from log_util import get_logger

log = get_logger(__name__)

HORAS_ANO = 8760


@dataclass
class ResultadoOtimizacaoHoraria:
    """Resultado da otimizacao LP horaria."""
    cenario: str
    horizonte_anos: int
    # Capacidades (mesma interface que ResultadoOtimizacao)
    kWp_FV: float
    kWh_BAT: float
    kW_EOL: float
    kW_HID: float = 0.0
    # Energias anuais agregadas
    E_fv_util_kWh: float = 0.0
    E_eol_util_kWh: float = 0.0
    E_hid_util_kWh: float = 0.0
    E_bat_carga_kWh: float = 0.0
    E_bat_desc_kWh: float = 0.0
    E_diesel_kWh: float = 0.0
    horas_diesel_ano: float = 0.0
    # Custos
    custo_anual_otimo_R: float = 0.0
    c_ex_implicito_R_kWh: float = 0.0
    CAPEX_otimo_R: float = 0.0
    fracao_renovavel_lp: float = 0.0
    # ENS — Energy Not Served (deficit anual)
    ENS_kWh_ano: float = 0.0
    horas_com_ens: float = 0.0
    # Status
    status: str = "OK"
    tempo_solver_s: float = 0.0
    # Perfis horarios (opcional)
    perfil_horario: Optional[pd.DataFrame] = field(default=None)


# Indices das variaveis auxiliares (relativo a cada hora)
# Adicionada ENS (Energy Not Served) + E_hid (hidrocinetica horaria)
I_E_FV = 0
I_E_DSL = 1
I_Q_CARGA = 2
I_Q_DESC = 3
I_SOC = 4
I_ENS = 5
I_E_HID = 6
N_AUX = 7


# Capacidades comuns (3 originais + hidrocinetica)
N_CAP = 4  # x_FV, x_BAT, x_EOL, x_HID


def _indice(h: int, var_idx: int, n_aux_vars: int = N_AUX) -> int:
    """Calcula indice da variavel auxiliar var_idx na hora h.

    Variaveis: [x_FV, x_BAT, x_EOL, x_HID,
                E_fv_uso[0], E_dsl[0], Q_carga[0], Q_desc[0], SoC[0],
                ENS[0], E_hid[0], E_fv_uso[1], ...]
    Indice de var_idx em [0, n_aux_vars) na hora h.
    """
    return N_CAP + h * n_aux_vars + var_idx


# Penalidade para ENS — alta o suficiente para o LP sempre preferir
# atender a carga, mas finita para permitir solucoes mesmo em deficit
# extremo. Equivalente a um valor de "VOLL" (Value of Lost Load).
# Valor padrao 100.000 R$/kWh seguindo praticas de microgrid LP.
ENS_PENALTY_R_KWH_DEFAULT = 100_000.0


def otimizar_horario(
    cen: Cenario,
    meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    permitir_eolica: bool = False,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    escalacao_diesel_aa: float = 0.02,
    salvar_perfil: bool = False,
    soc_ciclico: bool = True,
    penalidade_ens_R_kWh: float = ENS_PENALTY_R_KWH_DEFAULT,
    mapa_bsfc=None,
) -> ResultadoOtimizacaoHoraria:
    """Otimiza dimensionamento via LP horario 8760h.

    Diferentemente do MILP sazonal (otimizacao.py), este formula o
    problema com SoC dinamico hora-a-hora, capturando exatamente o
    acoplamento temporal FV-bateria. Solucao mais fiel ao despacho
    horario real, mas computacionalmente mais cara (~30s vs 0.5s).

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda (A/B/C) com perfil horario carga_kW_horaria.
    meteo : pd.DataFrame
        TMY 8760h.
    p_eco : ParametrosExergoEconomicos
        Use modo_rio_negro() em flutuantes amazonicos.
    salvar_perfil : bool, default False
        Se True, retorna DataFrame 8760h com perfis E_fv, E_dsl, SoC, etc.
    soc_ciclico : bool, default True
        Se True, impoe SoC[0] = SoC[8760] (ciclo anual fechado, fisicamente
        coerente para dimensionamento). Desabilitar (False) permite analise
        de sensibilidade onde a bateria pode terminar o ano em estado
        diferente do inicial — util para detectar quanta capacidade extra
        seria necessaria sem o vinculo ciclico.
    penalidade_ens_R_kWh : float, default 100_000
        Penalidade na funcao objetivo por kWh nao servido (Value of Lost
        Load). Alto para o LP preferir atender; finito para o modelo
        ser viavel mesmo em cenarios extremos de subdimensionamento.

    Returns
    -------
    ResultadoOtimizacaoHoraria
        Dataclass com x_FV, x_BAT, x_EOL otimos + agregados anuais.
    """
    t0 = time.time()

    # ── Perfis horarios das fontes ─────────────────────────────────────
    fv_1 = ModeloFotovoltaico(pot_instalada_kWp=1.0, bonus_PR=bonus_PR_fv)
    eol_1 = ModeloEolico(pot_nominal_kW=1.0, altura_hub_m=cen.altura_hub_eolico_m)
    hid_1 = ModeloHidrocinetica(pot_nominal_kW=1.0)
    ghi = meteo["GHI_W_m2"].to_numpy()
    T_amb = meteo["T_amb_C"].to_numpy()
    v_vento = meteo["v_vento_10m_ms"].to_numpy()
    P_fv_unit = fv_1.potencia_horaria(ghi, T_amb, ano=1)   # kW por kWp
    # NOTA: eolica horaria nao implementada nesta versao do LP horario
    # (x_EOL bounded em 0 abaixo); P_eol_unit ficaria para uso futuro
    v_rio = meteo["v_rio_ms"].to_numpy() if "v_rio_ms" in meteo.columns else None
    P_hid_unit = hid_1.potencia_horaria(v_rio, ano=1) if v_rio is not None else np.zeros_like(P_fv_unit)
    carga = cen.carga_kW_horaria  # kW
    _ = eol_1, v_vento  # silencia unused (eolica desabilitada por bound)

    # ── Parametros do sistema ──────────────────────────────────────────
    P_dsl_nom = max(cen.pico_kW * 1.5, 3.0)
    eta_sqrt = np.sqrt(BAT_ETA_ROUND_TRIP)
    C_rate = 0.5  # 0.5C de carga/descarga
    SoC_min_frac = 1.0 - BAT_DOD_MAX  # 0.20

    # CRFs e custos
    CRF_fv = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                       min(25, horizonte_anos))
    CRF_eol = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(20, horizonte_anos))
    CRF_bat = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(12, horizonte_anos))
    CRF_dsl = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(15, horizonte_anos))

    c_FV_kWp = (CRF_fv + p_eco.om_fv_pct) * p_eco.capex_fv_R_Wp_efetivo * 1000.0
    c_EOL_kW = (CRF_eol + p_eco.om_eolica_pct) * p_eco.capex_eolica_R_kW_efetivo
    c_BAT_kWh = (CRF_bat + p_eco.om_bateria_pct) * p_eco.capex_bateria_R_kWh_efetivo
    CRF_hid = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                          min(20, horizonte_anos))
    c_HID_kW = (CRF_hid + p_eco.om_hidro_pct) * p_eco.capex_hidro_R_kW_efetivo

    capex_diesel = P_dsl_nom * p_eco.capex_diesel_R_kW_efetivo
    anuidade_dsl_fixa = CRF_dsl * capex_diesel + p_eco.om_diesel_pct * capex_diesel

    # Custo variavel diesel (carga minima 30% — BSFC ~283 g/kWh)
    from otimizacao import preco_diesel_efetivo_R_L, LOAD_FRAC_DIESEL_MIN
    P_dsl_ref = LOAD_FRAC_DIESEL_MIN * P_dsl_nom
    ger = ModeloGeradorDiesel(pot_nominal_kW=P_dsl_nom, BSFC_g_kWh=bsfc_g_kWh,
                              mapa_bsfc=mapa_bsfc)
    L_por_h = ger.consumo_litros_hora(P_dsl_ref)
    consumo_L_por_kWh = L_por_h / P_dsl_ref if P_dsl_ref > 0 else 0.0
    preco_d_efetivo = preco_diesel_efetivo_R_L(
        p_eco.preco_diesel_R_L, escalacao_diesel_aa,
        p_eco.taxa_desconto_real, horizonte_anos)
    amb_por_kWh = (co2_g_kWh / 1e6 * p_eco.custo_CO2_R_ton
                   + nox_g_kWh / 1000.0 * p_eco.custo_NOx_R_kg
                   + fuligem_g_kWh / 1000.0 * p_eco.custo_fuligem_R_kg)
    comb_por_kWh = consumo_L_por_kWh * preco_d_efetivo
    om_por_kWh = p_eco.om_diesel_R_hora / P_dsl_ref
    c_dsl_kWh = comb_por_kWh + amb_por_kWh + om_por_kWh

    # ── Total de variaveis ─────────────────────────────────────────────
    # N_CAP capacidades (x_FV, x_BAT, x_EOL, x_HID) + N_AUX por hora
    n_vars = N_CAP + HORAS_ANO * N_AUX
    log.info("MILP horario: %d variaveis, %d horas (soc_ciclico=%s, ens_pen=%.0f R$/kWh)",
             n_vars, HORAS_ANO, soc_ciclico, penalidade_ens_R_kWh)

    # Vetor c (custos)
    c = np.zeros(n_vars)
    c[0] = c_FV_kWp        # x_FV
    c[1] = c_BAT_kWh       # x_BAT
    c[2] = c_EOL_kW        # x_EOL
    c[3] = c_HID_kW        # x_HID
    # Custo do diesel + penalidade ENS em cada hora
    for h in range(HORAS_ANO):
        c[_indice(h, I_E_DSL)] = c_dsl_kWh
        c[_indice(h, I_ENS)] = penalidade_ens_R_kWh

    # ── Restricoes A_ub @ x <= b_ub ────────────────────────────────────
    # Total inequacao:     8*8760 = 70080 (adicionada R_HID)
    n_ineq = 8 * HORAS_ANO
    A_ub = lil_matrix((n_ineq, n_vars))
    b_ub = np.zeros(n_ineq)

    row_id = 0
    for h in range(HORAS_ANO):
        # R1: E_fv_uso[h] - Y_fv[h] * x_FV <= 0
        A_ub[row_id, _indice(h, I_E_FV)] = 1.0
        A_ub[row_id, 0] = -P_fv_unit[h]
        b_ub[row_id] = 0.0
        row_id += 1

        # R2: E_dsl[h] <= P_dsl_nom (energia em kWh para dt=1h)
        A_ub[row_id, _indice(h, I_E_DSL)] = 1.0
        b_ub[row_id] = P_dsl_nom
        row_id += 1

        # R3: Q_carga[h] - C_rate * x_BAT <= 0
        A_ub[row_id, _indice(h, I_Q_CARGA)] = 1.0
        A_ub[row_id, 1] = -C_rate
        b_ub[row_id] = 0.0
        row_id += 1

        # R4: Q_desc[h] - C_rate * x_BAT <= 0
        A_ub[row_id, _indice(h, I_Q_DESC)] = 1.0
        A_ub[row_id, 1] = -C_rate
        b_ub[row_id] = 0.0
        row_id += 1

        # R5: -SoC[h] + (1 - DoD) * x_BAT <= 0  (SoC >= (1-DoD)*x_BAT)
        A_ub[row_id, _indice(h, I_SOC)] = -1.0
        A_ub[row_id, 1] = SoC_min_frac
        b_ub[row_id] = 0.0
        row_id += 1

        # R6: SoC[h] - x_BAT <= 0  (SoC <= x_BAT)
        A_ub[row_id, _indice(h, I_SOC)] = 1.0
        A_ub[row_id, 1] = -1.0
        b_ub[row_id] = 0.0
        row_id += 1

        # R_HID: E_hid[h] - Y_hid[h] * x_HID <= 0
        A_ub[row_id, _indice(h, I_E_HID)] = 1.0
        A_ub[row_id, 3] = -P_hid_unit[h]
        b_ub[row_id] = 0.0
        row_id += 1

        # R8: -E_fv_uso[h] - E_hid[h] + Q_carga[h] - Q_desc[h] - E_dsl[h] - ENS[h] <= -carga[h]
        # ENS[h] >= 0 (deficit nao servido); penalizado pesadamente no objetivo
        A_ub[row_id, _indice(h, I_E_FV)] = -1.0
        A_ub[row_id, _indice(h, I_E_HID)] = -1.0
        A_ub[row_id, _indice(h, I_Q_CARGA)] = 1.0
        A_ub[row_id, _indice(h, I_Q_DESC)] = -1.0
        A_ub[row_id, _indice(h, I_E_DSL)] = -1.0
        A_ub[row_id, _indice(h, I_ENS)] = -1.0
        b_ub[row_id] = -float(carga[h])
        row_id += 1

    # ── Restricoes A_eq @ x = b_eq ─────────────────────────────────────
    # R7: SoC[h+1] = SoC[h] + eta_sqrt*Q_carga[h] - Q_desc[h]/eta_sqrt
    #     => SoC[h+1] - SoC[h] - eta_sqrt*Q_carga[h] + Q_desc[h]/eta_sqrt = 0
    # h = 0..8758 (8759 transicoes)
    # R9 (opcional, soc_ciclico=True): SoC_final = SoC[0] — ciclo anual fechado
    n_eq_transicoes = HORAS_ANO - 1
    n_eq = HORAS_ANO if soc_ciclico else n_eq_transicoes
    A_eq = lil_matrix((n_eq, n_vars))
    b_eq = np.zeros(n_eq)

    for h in range(HORAS_ANO - 1):
        # SoC[h+1] - SoC[h] - eta*Q_carga[h] + Q_desc[h]/eta = 0
        A_eq[h, _indice(h + 1, I_SOC)] = 1.0
        A_eq[h, _indice(h, I_SOC)] = -1.0
        A_eq[h, _indice(h, I_Q_CARGA)] = -eta_sqrt
        A_eq[h, _indice(h, I_Q_DESC)] = 1.0 / eta_sqrt
        b_eq[h] = 0.0

    if soc_ciclico:
        # Ciclo anual fechado: SoC[8759] + eta*Q_carga[8759] - Q_desc[8759]/eta = SoC[0]
        h_last = HORAS_ANO - 1
        A_eq[h_last, _indice(0, I_SOC)] = 1.0
        A_eq[h_last, _indice(h_last, I_SOC)] = -1.0
        A_eq[h_last, _indice(h_last, I_Q_CARGA)] = -eta_sqrt
        A_eq[h_last, _indice(h_last, I_Q_DESC)] = 1.0 / eta_sqrt
        b_eq[h_last] = 0.0

    # ── Bounds ──────────────────────────────────────────────────────────
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    ub[0] = cen.pot_fv_max_kWp                              # x_FV
    ub[1] = max(10.0 * cen.consumo_anual_kWh / HORAS_ANO,
                cen.consumo_anual_kWh * 0.5)                # x_BAT
    ub[2] = 5.0 if permitir_eolica else 0.0                 # x_EOL
    ub[3] = max(cen.pico_kW * 1.5, 5.0)                     # x_HID

    # ── Solver ──────────────────────────────────────────────────────────
    log.info("Resolvendo LP horario (HiGHS)...")
    A_ub_sparse = csr_matrix(A_ub)
    A_eq_sparse = csr_matrix(A_eq)
    res = linprog(
        c=c,
        A_ub=A_ub_sparse, b_ub=b_ub,
        A_eq=A_eq_sparse, b_eq=b_eq,
        bounds=[(lb[i], ub[i]) for i in range(n_vars)],
        method="highs",
        options={"presolve": True},
    )
    elapsed = time.time() - t0
    log.info("LP horario resolveu em %.1fs (status=%s)", elapsed, res.status)

    if not res.success:
        return ResultadoOtimizacaoHoraria(
            cenario=cen.codigo, horizonte_anos=horizonte_anos,
            kWp_FV=0.0, kWh_BAT=0.0, kW_EOL=0.0,
            E_fv_util_kWh=0.0, E_eol_util_kWh=0.0,
            E_bat_carga_kWh=0.0, E_bat_desc_kWh=0.0,
            E_diesel_kWh=0.0, horas_diesel_ano=0.0,
            custo_anual_otimo_R=0.0, c_ex_implicito_R_kWh=0.0,
            CAPEX_otimo_R=0.0, fracao_renovavel_lp=0.0,
            ENS_kWh_ano=0.0, horas_com_ens=0.0,
            status=f"FAIL: {res.message}",
            tempo_solver_s=elapsed,
        )

    x = res.x
    x_fv = float(x[0])
    x_bat = float(x[1])
    x_eol = float(x[2])
    x_hid = float(x[3])

    # Agregados anuais
    E_fv_total = sum(float(x[_indice(h, I_E_FV)]) for h in range(HORAS_ANO))
    E_hid_total = sum(float(x[_indice(h, I_E_HID)]) for h in range(HORAS_ANO))
    E_dsl_total = sum(float(x[_indice(h, I_E_DSL)]) for h in range(HORAS_ANO))
    E_carga_total = sum(float(x[_indice(h, I_Q_CARGA)]) for h in range(HORAS_ANO))
    E_desc_total = sum(float(x[_indice(h, I_Q_DESC)]) for h in range(HORAS_ANO))
    horas_dsl = sum(1.0 for h in range(HORAS_ANO) if float(x[_indice(h, I_E_DSL)]) > 1e-6)
    ens_per_h = [float(x[_indice(h, I_ENS)]) for h in range(HORAS_ANO)]
    ENS_total = sum(ens_per_h)
    horas_ens = sum(1.0 for v in ens_per_h if v > 1e-6)

    capex = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
             + x_bat * p_eco.capex_bateria_R_kWh_efetivo
             + x_eol * p_eco.capex_eolica_R_kW_efetivo
             + x_hid * p_eco.capex_hidro_R_kW_efetivo
             + capex_diesel)
    # Custo total real (objetivo - penalidade ENS, ja que esta nao e custo monetario real)
    penalidade_total = ENS_total * penalidade_ens_R_kWh
    custo_total = float(res.fun + anuidade_dsl_fixa - penalidade_total)
    c_ex = custo_total / cen.consumo_anual_kWh if cen.consumo_anual_kWh > 0 else 0.0
    energia_servida = cen.consumo_anual_kWh - ENS_total
    frac_renov = max(0.0, 1.0 - E_dsl_total / energia_servida) if energia_servida > 0 else 0.0

    perfil_df = None
    if salvar_perfil:
        perfil_df = pd.DataFrame({
            "hora": np.arange(HORAS_ANO),
            "carga_kW": carga,
            "Y_fv_disp_kW": P_fv_unit * x_fv,
            "Y_hid_disp_kW": P_hid_unit * x_hid,
            "E_fv_uso_kWh": [float(x[_indice(h, I_E_FV)]) for h in range(HORAS_ANO)],
            "E_hid_uso_kWh": [float(x[_indice(h, I_E_HID)]) for h in range(HORAS_ANO)],
            "E_dsl_kWh": [float(x[_indice(h, I_E_DSL)]) for h in range(HORAS_ANO)],
            "Q_carga_kWh": [float(x[_indice(h, I_Q_CARGA)]) for h in range(HORAS_ANO)],
            "Q_desc_kWh": [float(x[_indice(h, I_Q_DESC)]) for h in range(HORAS_ANO)],
            "SoC_kWh": [float(x[_indice(h, I_SOC)]) for h in range(HORAS_ANO)],
            "ENS_kWh": ens_per_h,
        })

    return ResultadoOtimizacaoHoraria(
        cenario=cen.codigo, horizonte_anos=horizonte_anos,
        kWp_FV=x_fv, kWh_BAT=x_bat, kW_EOL=x_eol, kW_HID=x_hid,
        E_fv_util_kWh=E_fv_total, E_eol_util_kWh=0.0,
        E_hid_util_kWh=E_hid_total,
        E_bat_carga_kWh=E_carga_total, E_bat_desc_kWh=E_desc_total,
        E_diesel_kWh=E_dsl_total, horas_diesel_ano=horas_dsl,
        custo_anual_otimo_R=custo_total, c_ex_implicito_R_kWh=c_ex,
        CAPEX_otimo_R=capex, fracao_renovavel_lp=frac_renov,
        ENS_kWh_ano=ENS_total, horas_com_ens=horas_ens,
        status="OK", tempo_solver_s=elapsed,
        perfil_horario=perfil_df,
    )


if __name__ == "__main__":
    from cenarios import construir_cenarios
    from meteorologia import gerar_tmy_manaus

    cens = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p_eco = ParametrosExergoEconomicos.modo_rio_negro()

    print("=== LP horario 8760h - Cenario A ===")
    o = otimizar_horario(cens["A"], meteo, p_eco,
                          horizonte_anos=15, bonus_PR_fv=1.07,
                          salvar_perfil=True)
    print(f"Status:       {o.status}")
    print(f"Tempo solver: {o.tempo_solver_s:.1f}s")
    print(f"FV:           {o.kWp_FV:.2f} kWp")
    print(f"BAT:          {o.kWh_BAT:.2f} kWh")
    print(f"HID:          {o.kW_HID:.3f} kW")
    print(f"E_fv:         {o.E_fv_util_kWh:.1f} kWh/ano")
    print(f"E_hid:        {o.E_hid_util_kWh:.1f} kWh/ano")
    print(f"E_diesel:     {o.E_diesel_kWh:.1f} kWh/ano")
    print(f"h_diesel:     {o.horas_diesel_ano:.0f} h/ano")
    print(f"CAPEX:        R$ {o.CAPEX_otimo_R:,.0f}")
    print(f"c_ex:         {o.c_ex_implicito_R_kWh:.3f} R$/kWh")
    print(f"frac_renov:   {o.fracao_renovavel_lp*100:.1f}%")
