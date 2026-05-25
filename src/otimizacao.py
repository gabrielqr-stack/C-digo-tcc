"""
otimizacao.py — Dimensionamento otimo do sistema hibrido (FV + BAT + EOL +
HIDROCINETICA + diesel) via MILP sazonal.

Formulacao MILP (Mixed Integer Linear Programming) com decomposicao
sazonal para Manaus (estacao umida Dez-Mai vs estacao seca Jun-Nov) e
hidrocinetica fluvial (Smart Free Stream) como 4a fonte renovavel:

  Variaveis continuas (>= 0):
    x_FV         (kWp)    : potencia FV instalada (anual)
    x_BAT        (kWh)    : capacidade da bateria (anual)
    x_EOL        (kW)     : potencia eolica (anual)
    x_HID        (kW)     : potencia hidrocinetica (anual)
    Por estacao s in {umida, seca}:
      E_fv_dir_s (kWh)    : FV entregue diretamente a carga diurna
      E_fv_bat_s (kWh)    : FV carregado na bateria
      E_eol_s    (kWh)    : eolica utilizada
      E_hid_s    (kWh)    : hidrocinetica utilizada
      E_bat_s_s  (kWh)    : energia liquida entregue pela bateria
      E_dsl_s    (kWh)    : energia entregue pelo diesel

  Variavel binaria (item 4):
    y_dsl ∈ {0,1}         : se o diesel e USADO (ON/OFF anual)

  Total: 17 variaveis (4 capacidades + 1 binario + 12 fluxos sazonais).

  Objetivo (minimizar custo anual total):
    anuidade_FV*x_FV + anuidade_BAT*x_BAT + anuidade_EOL*x_EOL
    + anuidade_HID*x_HID
    + sum_s (c_dsl_kWh * E_dsl_s)
    + anuidade diesel fixo (sempre paga — backup off-grid mandatorio)

  Restricoes por estacao (R1-R6 replicadas para s = umida, seca):
    R1_s:    E_fv_dir_s + E_fv_bat_s <= Y_fv_s * x_FV
    R2_s:    E_fv_dir_s <= E_dia_s
    R3_s:    E_eol_s <= Y_eol_s * frac_eol_util_s * x_EOL
    R3hid_s: E_hid_s <= Y_hid_s * frac_hid_util_s * x_HID
    R4_s:    E_bat_s_s <= eta_rt * E_fv_bat_s
    R5_s:    E_bat_s_s <= ciclos_s * DoD * x_BAT
    R6_s:    E_fv_dir_s + E_eol_s + E_hid_s + E_bat_s_s + E_dsl_s >= E_carga_s

  Restricoes de acoplamento binario (item 4):
    R7:  sum_s E_dsl_s <= E_dsl_max * y_dsl       (sem diesel se y=0)
    R8:  sum_s E_dsl_s >= E_dsl_min * y_dsl       (carga minima 30%)

  Restricao de incerteza/backup mandatorio (item 7):
    R9:  sum_s E_dsl_s >= alpha_incerteza * E_carga_anual  (so se alpha>0)
    + y_dsl fixado em 1 quando alpha_incerteza > 0

Onde E_dsl_min = 0.30 * P_dsl_nom * 100h = energia minima anual se diesel
e usado (corresponde a operar 100h/ano em carga minima); E_dsl_max =
P_dsl_nom * 8760h. O custo c_dsl_kWh usa BSFC em carga minima 30%
(bsfc_carga_parcial(0.30) = 282.7 g/kWh, ~30% pior que plena carga),
capturando a penalidade fisica da curva U.

Decomposicao sazonal (item 5):
  estacao_umida: Dez-Mai (6 meses) — GHI media ~4.50 kWh/m2/dia
  estacao_seca:  Jun-Nov (6 meses) — GHI media ~5.40 kWh/m2/dia
Diferenca de ~16% no recurso solar entre estacoes — significativa para
o dimensionamento da bateria (estacao umida com mais nuvens demanda
mais armazenamento).

Pos-otimo: o dimensionamento resultante e simulado com o modulo 'despacho'
(8760h reais) para obter fracao renovavel, CO2 e curtailment.

Sensibilidade temporal: o MILP e re-resolvido para horizontes 10, 15 e
25 anos (altera CRF de todos os CAPEXs anualizados).

Solver: scipy.optimize.milp (HiGHS branch-and-bound). Pequeno overhead
(~0.5s) vs LP continuo, mas captura corretamente o trade-off discreto
diesel ON/OFF e a sazonalidade do recurso renovavel.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
# Nota: linprog ainda e importado pelo otimizacao_extensoes para os sweeps
# de sensibilidade que usam LP continuo. Aqui usamos apenas milp.

from cenarios import Cenario
from configuracoes import identificar_equivalente
from despacho import construir_sistema_padrao, simular_despacho
from exergoeconomia import (AnaliseExergoEconomicaHibrido,
                            ParametrosExergoEconomicos,
                            analisar_sistema, fator_recuperacao_capital)
from fontes_renovaveis import (BAT_CICLOS_ANO_ESTIMADO, BAT_DOD_MAX,
                               BAT_ETA_ROUND_TRIP, BSFC_PADRAO_G_KWH,
                               BONUS_PR_FV_PADRAO, ModeloBateria, ModeloEolico,
                               ModeloFotovoltaico, ModeloGeradorDiesel)
from progressao_linear import (ParametrosProjecao, calcular_baseline_diesel,
                               projetar_configuracao)

NOME_CONFIG_OTIMA = "CONFIG OTIMA"
# Sentinela (string) da solucao otima do LP/MILP. NAO e entry do catalogo.
# A topologia fisica fica em `config_equivalente` (C1..C30).
CODIGO_CONFIG_OTIMA = "OTIMO"
PCI_DIESEL_KWH_L = 10.03
HORAS_ANO = 8760.0
GHI_LIMIAR_DIA = 100.0  # W/m2 acima do qual considera-se "dia"

# Linearizacao da carga de operacao do diesel — usado para calcular o BSFC
# (Curva U) representativo da operacao no LP agregado.
#
# Justificativa de LOAD_FRAC_LP = 0.50:
#   * Sistemas hibridos (C15 = FV+BAT+DSL) operam o diesel apenas para
#     fechar deficits noturnos quando a bateria esta descarregada — carga
#     tipica 30-50% da nominal (vs. 70% de operacao pura-diesel).
#   * BSFC ~15% pior em carga parcial (218.4 -> 251.2 g/kWh), capturando
#     a penalidade fisica da curva U sem eliminar o diesel do otimo.
#   * Refinamento iterativo (load_frac -> LOAD_FRAC_MIN=0.30) reproduz o
#     comportamento limite teorico mas elimina o diesel do otimo do LP,
#     o que e fisicamente correto mas inviavel praticamente (necessidade
#     de backup em estruturas flutuantes off-grid). Mantem-se o refinamento
#     desabilitado por default (max_iter_bsfc=1) e disponivel para analise
#     de sensibilidade futura.
LOAD_FRAC_LP = 0.50         # carga representativa em operacao hibrida (legacy)
LOAD_FRAC_MIN = 0.30        # piso fisico = pot_minima_frac do ModeloGeradorDiesel
LOAD_FRAC_MAX = 1.00

# ─── Decomposicao sazonal Manaus (item 5) ──────────────────────────────
# Estacao UMIDA (Dez-Mai): nuvens, chuvas frequentes, GHI ~4.50 kWh/m2/dia
# Estacao SECA  (Jun-Nov): ceu mais claro, GHI ~5.40 kWh/m2/dia
SEASONS = {
    "umida": [12, 1, 2, 3, 4, 5],   # 6 meses
    "seca":  [6, 7, 8, 9, 10, 11],  # 6 meses
}
SEASON_NAMES = ["umida", "seca"]

# Carga minima do diesel quando usado (item 4)
# Se y_dsl=1, exige operacao de pelo menos 100 horas por ano em carga
# minima (0.30 * P_nom), capturando o custo de comissionamento e a
# operacao discreta tipica de geradores stand-by.
HORAS_MIN_DIESEL_SE_USADO = 100.0
LOAD_FRAC_DIESEL_MIN = 0.30   # carga minima fisica do MWM D229-6

# Custo de partida do diesel (desgaste a cada ON event)
# Literatura: ~50-200 R$/partida em geradores estacionarios de 5-20 kW.
# Em sistemas hibridos, o diesel parte tipicamente 100-300 vezes/ano
# (deficits noturnos quando bat descarrega). O custo total anual de
# partidas e contabilizado como uma penalidade fixa no objetivo MILP
# quando y_dsl=1 (proxy para ciclos de termico, partida fria, e
# desgaste do alternador). Valores conservadores adotados:
CUSTO_PARTIDA_DIESEL_R = 100.0       # R$ por partida (vida da bateria de partida + oleo)
N_PARTIDAS_ANO_SE_USADO = 150        # partidas/ano em regime hibrido tipico

# Indice de incerteza - reserva mandatoria do diesel (item 7)
#
# Em sistemas off-grid, o motor diesel cumpre funcao de BACKUP MANDATORIO
# contra variabilidade climatica (FV/eolica/hidro produzindo abaixo da
# media), variabilidade de demanda (picos sazonais nao previstos no LP
# agregado) e falhas de componentes. A norma ANEEL 482/2012 e a literatura
# de microgrids isolados (HOMER Pro, IEEE 1547) tratam o backup termico
# como requisito de confiabilidade off-grid.
#
# O valor default 0.125 (12.5%) e CALIBRADO empiricamente pela discrepancia
# entre o LP sazonal (fracao renovavel 100%) e o despacho horario 8760h
# pos-otimo (87.5% no cenario A, 87.6% no C). Esse gap representa deficits
# horarios que o LP agregado nao captura - exatamente o que o motor cobre
# em operacao real. Ver tabela_otimizacao.csv (coluna fracao_renovavel_real).
#
# Quando alpha_incerteza > 0, o MILP:
#   - fixa y_dsl = 1 (motor obrigatoriamente ativo)
#   - adiciona R9: sum_s E_dsl_s >= alpha * E_carga_anual
#
# Use alpha_incerteza=0.0 nas analises Pareto teoricas (fronteira CAPEX/CO2
# com extremo 100% renovavel) e em estudos academicos onde o backup nao se
# aplica (sistemas conectados a grid, por exemplo).
ALPHA_INCERTEZA_DEFAULT = 0.125      # 12.5% da demanda anual coberta pelo diesel


def preco_diesel_efetivo_R_L(preco_inicial_R_L: float,
                             escalacao_real_aa: float,
                             taxa_desconto_real: float,
                             horizonte_anos: int) -> float:
    """Preco diesel EFETIVO (NPV-weighted) ao longo do horizonte do LP.

    O LP enxergaria apenas o preco do ano 1 — ignorando a escalacao real
    do diesel (default 2% a.a. acima do IPCA, em progressao_linear.py) e
    a desvalorizacao do dinheiro pelo desconto. O preco efetivo e a media
    ponderada pelos fatores de desconto, fechando a coerencia entre o
    custo anual do LP e o VPL pos-otimo.

    Formula:
        sum_{a=1..H} preco(a) * df(a) / sum_{a=1..H} df(a)
        preco(a) = preco_0 * (1+g)^(a-1)
        df(a)    = 1/(1+r)^a
    """
    pesos = 0.0
    soma = 0.0
    for ano in range(1, horizonte_anos + 1):
        preco_ano = preco_inicial_R_L * (1.0 + escalacao_real_aa) ** (ano - 1)
        peso = 1.0 / (1.0 + taxa_desconto_real) ** ano
        soma += preco_ano * peso
        pesos += peso
    return soma / pesos if pesos > 0 else preco_inicial_R_L


# ---------------------------------------------------------------------------
# Coeficientes fisicos pre-computados por cenario (versao SAZONAL)
# ---------------------------------------------------------------------------
@dataclass
class CoeficientesFisicos:
    """Coeficientes fisicos do MILP sazonal.

    Campos *_por_estacao sao dicts {nome_estacao: valor} com as chaves
    definidas em SEASON_NAMES. Os agregados anuais sao mantidos por
    compatibilidade com codigo legado (resultados pos-otimo).
    """
    cenario: str
    # Agregados anuais (compatibilidade)
    E_carga_kWh: float
    E_dia_kWh: float
    E_noite_kWh: float
    pico_kW: float
    yield_fv_kWh_kWp: float
    yield_eol_kWh_kW: float
    yield_hid_kWh_kW: float
    frac_eol_util: float
    frac_hid_util: float
    P_fv_max_kWp: float
    consumo_L_por_kWh_diesel: float
    P_diesel_ref_kW: float
    P_diesel_nom_kW: float
    # Sazonais (item 5)
    E_carga_por_estacao: Dict[str, float] = field(default_factory=dict)
    E_dia_por_estacao: Dict[str, float] = field(default_factory=dict)
    E_noite_por_estacao: Dict[str, float] = field(default_factory=dict)
    yield_fv_por_estacao: Dict[str, float] = field(default_factory=dict)
    yield_eol_por_estacao: Dict[str, float] = field(default_factory=dict)
    yield_hid_por_estacao: Dict[str, float] = field(default_factory=dict)
    frac_eol_util_por_estacao: Dict[str, float] = field(default_factory=dict)
    frac_hid_util_por_estacao: Dict[str, float] = field(default_factory=dict)
    fracao_ano_por_estacao: Dict[str, float] = field(default_factory=dict)


def _computar_coeficientes(cen: Cenario, meteo: pd.DataFrame,
                           bsfc_g_kWh: float,
                           bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
                           load_frac_dsl: float = LOAD_FRAC_DIESEL_MIN,
                           mapa_bsfc=None,
                           ) -> CoeficientesFisicos:
    """Pre-computa os coeficientes fisicos do MILP sazonal.

    load_frac_dsl define o ponto de linearizacao do consumo do diesel:
    com MILP (item 4) o diesel so opera se y_dsl=1 e a operacao deve ser
    em carga >= 30%. Logo, o BSFC representativo e o de carga minima
    (0.30 = LOAD_FRAC_DIESEL_MIN). Isso captura o pior caso fisico:
    ~283 g/kWh (vs 218 em plena carga = +30% de combustivel).
    """
    from fontes_renovaveis import ModeloHidrocinetica
    fv_1 = ModeloFotovoltaico(pot_instalada_kWp=1.0, bonus_PR=bonus_PR_fv)
    eol_1 = ModeloEolico(pot_nominal_kW=1.0, altura_hub_m=cen.altura_hub_eolico_m)
    hid_1 = ModeloHidrocinetica(pot_nominal_kW=1.0)
    ghi = meteo["GHI_W_m2"].to_numpy()
    P_fv = fv_1.potencia_horaria(ghi, meteo["T_amb_C"].to_numpy(), ano=1)
    P_eol = eol_1.potencia_horaria(meteo["v_vento_10m_ms"].to_numpy(), ano=1)
    v_rio = meteo["v_rio_ms"].to_numpy() if "v_rio_ms" in meteo.columns else None
    P_hid = hid_1.potencia_horaria(v_rio, ano=1) if v_rio is not None else np.zeros_like(P_fv)
    Y_fv = float(P_fv.sum())
    Y_eol = float(P_eol.sum())
    Y_hid = float(P_hid.sum())

    carga = cen.carga_kW_horaria
    mask_dia = ghi > GHI_LIMIAR_DIA
    E_dia = float(carga[mask_dia].sum())
    E_noite = float(carga[~mask_dia].sum())

    # Fracao eolica utilizavel
    util_eol = np.minimum(P_eol, carga).sum()
    frac_eol = float(util_eol / Y_eol) if Y_eol > 0 else 0.0
    util_hid = np.minimum(P_hid, carga).sum()
    frac_hid = float(util_hid / Y_hid) if Y_hid > 0 else 0.0

    # ── Decomposicao sazonal (item 5) ─────────────────────────────────
    mes_h = meteo["mes"].to_numpy() if "mes" in meteo.columns else \
            (np.arange(len(meteo)) // 730 + 1).clip(1, 12)
    E_carga_por_estacao, E_dia_por_estacao, E_noite_por_estacao = {}, {}, {}
    yield_fv_por_estacao, yield_eol_por_estacao, yield_hid_por_estacao = {}, {}, {}
    frac_eol_util_por_estacao, frac_hid_util_por_estacao = {}, {}
    fracao_ano_por_estacao = {}

    for nome, meses in SEASONS.items():
        mask_s = np.isin(mes_h, meses)
        E_carga_por_estacao[nome] = float(carga[mask_s].sum())
        E_dia_por_estacao[nome] = float(carga[mask_s & mask_dia].sum())
        E_noite_por_estacao[nome] = float(carga[mask_s & ~mask_dia].sum())
        yield_fv_por_estacao[nome] = float(P_fv[mask_s].sum())
        yield_eol_por_estacao[nome] = float(P_eol[mask_s].sum())
        yield_hid_por_estacao[nome] = float(P_hid[mask_s].sum())
        util_eol_s = np.minimum(P_eol[mask_s], carga[mask_s]).sum()
        frac_eol_util_por_estacao[nome] = (
            float(util_eol_s / yield_eol_por_estacao[nome])
            if yield_eol_por_estacao[nome] > 0 else 0.0)
        util_hid_s = np.minimum(P_hid[mask_s], carga[mask_s]).sum()
        frac_hid_util_por_estacao[nome] = (
            float(util_hid_s / yield_hid_por_estacao[nome])
            if yield_hid_por_estacao[nome] > 0 else 0.0)
        fracao_ano_por_estacao[nome] = float(mask_s.sum() / HORAS_ANO)

    # ── Diesel (carga minima — item 4) ────────────────────────────────
    P_dsl_nom = max(cen.pico_kW * 1.5, 3.0)
    load_frac_dsl = float(np.clip(load_frac_dsl, LOAD_FRAC_MIN, LOAD_FRAC_MAX))
    P_dsl_ref = load_frac_dsl * P_dsl_nom
    ger = ModeloGeradorDiesel(pot_nominal_kW=P_dsl_nom, BSFC_g_kWh=bsfc_g_kWh,
                              mapa_bsfc=mapa_bsfc)
    L_por_h = ger.consumo_litros_hora(P_dsl_ref)
    consumo_L_por_kWh = L_por_h / P_dsl_ref if P_dsl_ref > 0 else 0.0

    return CoeficientesFisicos(
        cenario=cen.codigo,
        E_carga_kWh=cen.consumo_anual_kWh,
        E_dia_kWh=E_dia,
        E_noite_kWh=E_noite,
        pico_kW=cen.pico_kW,
        yield_fv_kWh_kWp=Y_fv,
        yield_eol_kWh_kW=Y_eol,
        yield_hid_kWh_kW=Y_hid,
        frac_eol_util=frac_eol,
        frac_hid_util=frac_hid,
        P_fv_max_kWp=cen.pot_fv_max_kWp,
        consumo_L_por_kWh_diesel=consumo_L_por_kWh,
        P_diesel_ref_kW=P_dsl_ref,
        P_diesel_nom_kW=P_dsl_nom,
        E_carga_por_estacao=E_carga_por_estacao,
        E_dia_por_estacao=E_dia_por_estacao,
        E_noite_por_estacao=E_noite_por_estacao,
        yield_fv_por_estacao=yield_fv_por_estacao,
        yield_eol_por_estacao=yield_eol_por_estacao,
        yield_hid_por_estacao=yield_hid_por_estacao,
        frac_eol_util_por_estacao=frac_eol_util_por_estacao,
        frac_hid_util_por_estacao=frac_hid_util_por_estacao,
        fracao_ano_por_estacao=fracao_ano_por_estacao,
    )


# ---------------------------------------------------------------------------
# LP construction
# ---------------------------------------------------------------------------
@dataclass
class ResultadoOtimizacao:
    cenario: str
    horizonte_anos: int
    kWp_FV: float
    kWh_BAT: float
    kW_EOL: float
    kW_HID: float = 0.0
    horas_diesel_ano: float = 0.0      # h_dsl = E_dsl / P_dsl_ref
    E_fv_direto_kWh: float = 0.0
    E_fv_para_bat_kWh: float = 0.0
    E_eol_util_kWh: float = 0.0
    E_hid_util_kWh: float = 0.0
    E_bat_saida_kWh: float = 0.0
    E_diesel_kWh: float = 0.0
    custo_anual_otimo_R: float = 0.0
    c_ex_implicito_R_kWh: float = 0.0
    CAPEX_otimo_R: float = 0.0
    fracao_renovavel_lp: float = 0.0
    status: str = "OK"
    detalhe_obj_R: Dict[str, float] = field(default_factory=dict)
    # Equivalente nomeada (C1..C14, C16..C31) identificada por tolerancia
    config_equivalente: str = ""        # codigo
    config_equivalente_nome: str = ""   # nome legivel
    # Mix energetico (% da demanda total anual E_carga atendido por cada fonte)
    # Obs: share_bat_pct e percentual intermediado (bateria nao e fonte primaria,
    #      apenas reencaminha FV/EOL). FV+EOL+HID+Diesel devem somar ~100% (modulo deficit).
    share_fv_pct: float = 0.0           # % FV (direto + enviado a bateria)
    share_eol_pct: float = 0.0          # % eolica utilizada
    share_hid_pct: float = 0.0          # % hidrocinetica utilizada
    share_bat_pct: float = 0.0          # % intermediado pela bateria (saida)
    share_diesel_pct: float = 0.0       # % diesel


# Indices das variaveis no MILP sazonal:
#   [0..3] capacidades anuais: x_FV, x_BAT, x_EOL, x_HID
#   [4]    binario diesel y_dsl
#   [5..10]  estacao UMIDA: E_fv_dir, E_fv_bat, E_eol, E_hid, E_bat_s, E_dsl
#   [11..16] estacao SECA:  E_fv_dir, E_fv_bat, E_eol, E_hid, E_bat_s, E_dsl
IDX_MILP = {
    "x_FV": 0, "x_BAT": 1, "x_EOL": 2, "x_HID": 3, "y_dsl": 4,
    "E_fv_dir_umida": 5, "E_fv_bat_umida": 6, "E_eol_umida": 7,
    "E_hid_umida": 8, "E_bat_s_umida": 9, "E_dsl_umida": 10,
    "E_fv_dir_seca": 11, "E_fv_bat_seca": 12, "E_eol_seca": 13,
    "E_hid_seca": 14, "E_bat_s_seca": 15, "E_dsl_seca": 16,
}
N_VAR_MILP = 17

# Mapeamento por estacao para auto-geracao das restricoes
def _idx_estacao(estacao: str) -> Dict[str, int]:
    return {
        "E_fv_dir": IDX_MILP[f"E_fv_dir_{estacao}"],
        "E_fv_bat": IDX_MILP[f"E_fv_bat_{estacao}"],
        "E_eol":    IDX_MILP[f"E_eol_{estacao}"],
        "E_hid":    IDX_MILP[f"E_hid_{estacao}"],
        "E_bat_s":  IDX_MILP[f"E_bat_s_{estacao}"],
        "E_dsl":    IDX_MILP[f"E_dsl_{estacao}"],
    }


def _construir_milp(
    coef: CoeficientesFisicos,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int,
    co2_g_kWh: float,
    nox_g_kWh: float,
    fuligem_g_kWh: float,
    permitir_eolica: bool = True,
    escalacao_diesel_aa: float = 0.02,
    alpha_incerteza: float = ALPHA_INCERTEZA_DEFAULT,
) -> tuple:
    """Constroi o MILP sazonal com binario de operacao do diesel.

    Parameters
    ----------
    coef : CoeficientesFisicos
        Coeficientes fisicos pre-computados (yields sazonais, demanda, etc.).
    p_eco : ParametrosExergoEconomicos
        Parametros economicos (CAPEX, OM, taxa de desconto). USA capex
        EFETIVOS (com fator amazonia se modo_rio_negro).
    horizonte_anos : int
        Horizonte de projeto em anos (10/15/25 tipicos). Define os CRFs.
    co2_g_kWh, nox_g_kWh, fuligem_g_kWh : float
        Emissoes especificas do diesel (g/kWh).
    permitir_eolica : bool, default True
        Se False, x_EOL fixo em 0.
    escalacao_diesel_aa : float, default 0.02
        Escalacao real anual do preco diesel (vs IPCA). Usado em
        preco_diesel_efetivo_R_L para calcular o preco NPV-weighted.

    Returns
    -------
    c : ndarray (N_VAR_MILP,)
        Vetor de custos da funcao objetivo.
    A_ub : ndarray (n_restr, N_VAR_MILP)
        Matriz de coeficientes das restricoes A_ub @ x <= b_ub.
    b_ub : ndarray (n_restr,)
        Vetor de limites superiores das restricoes.
    lb : ndarray (N_VAR_MILP,)
        Limites inferiores das variaveis (todos 0).
    ub : ndarray (N_VAR_MILP,)
        Limites superiores das variaveis (1.0 para y_dsl, capacidades fisicas).
    anuidade_dsl_fixa : float
        Anuidade fixa do diesel (CAPEX + OM independente do uso).
    """

    # --- CRFs ---
    CRF_fv = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                       min(25, horizonte_anos))
    CRF_eol = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(20, horizonte_anos))
    CRF_bat = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(12, horizonte_anos))
    CRF_dsl = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                        min(15, horizonte_anos))

    # Custos por unidade de capacidade (anualizados + OM)
    # IMPORTANTE: usa CAPEX EFETIVO (com fator logistico amazonia + estrutura
    # flutuante, quando modo_rio_negro). Versoes anteriores usavam o raw,
    # subestimando o CAPEX em ~17-19% no modo Rio Negro.
    c_FV_kWp = (CRF_fv + p_eco.om_fv_pct) * p_eco.capex_fv_R_Wp_efetivo * 1000.0
    c_EOL_kW = (CRF_eol + p_eco.om_eolica_pct) * p_eco.capex_eolica_R_kW_efetivo
    c_BAT_kWh = (CRF_bat + p_eco.om_bateria_pct) * p_eco.capex_bateria_R_kWh_efetivo
    # Hidrocinetica — vida util 20 anos, OM 2.5%
    CRF_hid = fator_recuperacao_capital(p_eco.taxa_desconto_real,
                                          min(20, horizonte_anos))
    c_HID_kW = (CRF_hid + p_eco.om_hidro_pct) * p_eco.capex_hidro_R_kW_efetivo

    # Diesel fixo (CAPEX + OM anualizado — backup mandatorio off-grid)
    capex_diesel = coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo
    anuidade_dsl_fixa = CRF_dsl * capex_diesel + p_eco.om_diesel_pct * capex_diesel

    # Custo por kWh de diesel (em carga minima 30% = pior caso da curva U)
    m_CO2_por_kWh = co2_g_kWh / 1e6
    m_NOx_por_kWh = nox_g_kWh / 1000.0
    m_F_por_kWh = fuligem_g_kWh / 1000.0
    amb_por_kWh = (m_CO2_por_kWh * p_eco.custo_CO2_R_ton
                   + m_NOx_por_kWh * p_eco.custo_NOx_R_kg
                   + m_F_por_kWh * p_eco.custo_fuligem_R_kg)
    preco_d_efetivo = preco_diesel_efetivo_R_L(
        p_eco.preco_diesel_R_L, escalacao_diesel_aa,
        p_eco.taxa_desconto_real, horizonte_anos)
    comb_por_kWh = coef.consumo_L_por_kWh_diesel * preco_d_efetivo
    om_por_kWh = p_eco.om_diesel_R_hora / coef.P_diesel_ref_kW
    c_dsl_kWh = comb_por_kWh + amb_por_kWh + om_por_kWh

    # Custo de partida anual (proxy para desgaste a cada ON event do diesel)
    # Item 6 da auditoria: adiciona realismo ao MILP — diesel em hibrido
    # parte 100-300x/ano, com ~100 R$ de desgaste por partida.
    custo_partidas_anual_R = CUSTO_PARTIDA_DIESEL_R * N_PARTIDAS_ANO_SE_USADO

    # Vetor c (custo por variavel)
    c = np.zeros(N_VAR_MILP)
    c[IDX_MILP["x_FV"]] = c_FV_kWp
    c[IDX_MILP["x_BAT"]] = c_BAT_kWh
    c[IDX_MILP["x_EOL"]] = c_EOL_kW
    c[IDX_MILP["x_HID"]] = c_HID_kW
    # y_dsl=1 implica pagar o custo anual de partidas (penalidade fixa)
    c[IDX_MILP["y_dsl"]] = custo_partidas_anual_R
    for s in SEASON_NAMES:
        c[IDX_MILP[f"E_dsl_{s}"]] = c_dsl_kWh

    # --- Restricoes A_ub @ x <= b_ub ---
    A: List[np.ndarray] = []
    b: List[float] = []

    # Constantes da bateria importadas de fontes_renovaveis (single source)
    eta_rt = BAT_ETA_ROUND_TRIP
    DoD = BAT_DOD_MAX
    ciclos_ano_total = float(BAT_CICLOS_ANO_ESTIMADO)

    # Constantes para Big-M do binario
    max_dsl_anual = coef.P_diesel_nom_kW * HORAS_ANO
    E_dsl_min_anual = (LOAD_FRAC_DIESEL_MIN * coef.P_diesel_nom_kW
                       * HORAS_MIN_DIESEL_SE_USADO)

    for s in SEASON_NAMES:
        iE = _idx_estacao(s)
        Yfv_s = coef.yield_fv_por_estacao[s]
        Yeol_s = coef.yield_eol_por_estacao[s]
        Yhid_s = coef.yield_hid_por_estacao[s]
        frac_eol_s = coef.frac_eol_util_por_estacao[s]
        frac_hid_s = coef.frac_hid_util_por_estacao[s]
        E_dia_s = coef.E_dia_por_estacao[s]
        E_carga_s = coef.E_carga_por_estacao[s]

        # R1_s: E_fv_dir_s + E_fv_bat_s <= Y_fv_s * x_FV
        row = np.zeros(N_VAR_MILP)
        row[iE["E_fv_dir"]] = 1.0
        row[iE["E_fv_bat"]] = 1.0
        row[IDX_MILP["x_FV"]] = -Yfv_s
        A.append(row); b.append(0.0)

        # R2_s: E_fv_dir_s <= E_dia_s
        row = np.zeros(N_VAR_MILP)
        row[iE["E_fv_dir"]] = 1.0
        A.append(row); b.append(E_dia_s)

        # R3_s: E_eol_s <= Y_eol_s * frac_eol_s * x_EOL
        row = np.zeros(N_VAR_MILP)
        row[iE["E_eol"]] = 1.0
        row[IDX_MILP["x_EOL"]] = -Yeol_s * frac_eol_s
        A.append(row); b.append(0.0)

        # R3hid_s: E_hid_s <= Y_hid_s * frac_hid_s * x_HID
        row = np.zeros(N_VAR_MILP)
        row[iE["E_hid"]] = 1.0
        row[IDX_MILP["x_HID"]] = -Yhid_s * frac_hid_s
        A.append(row); b.append(0.0)

        # R4_s: E_bat_s_s <= eta_rt * E_fv_bat_s
        row = np.zeros(N_VAR_MILP)
        row[iE["E_bat_s"]] = 1.0
        row[iE["E_fv_bat"]] = -eta_rt
        A.append(row); b.append(0.0)

        # R6_s: -(E_fv_dir_s + E_eol_s + E_hid_s + E_bat_s_s + E_dsl_s) <= -E_carga_s
        row = np.zeros(N_VAR_MILP)
        row[iE["E_fv_dir"]] = -1.0
        row[iE["E_eol"]] = -1.0
        row[iE["E_hid"]] = -1.0
        row[iE["E_bat_s"]] = -1.0
        row[iE["E_dsl"]] = -1.0
        A.append(row); b.append(-E_carga_s)

    # R5 (ANUAL — soma dos 2 fluxos sazonais):
    # sum_s E_bat_s_s <= 250 * DoD * x_BAT
    # Antes era per-season (125 ciclos cada), mas isso forcava a bateria a
    # ciclar IGUALMENTE nas duas estacoes. A restricao anual permite alocar
    # mais ciclos na estacao umida (mais nuvens => maior demanda de armazen.)
    # sem violar o limite de 6000 ciclos / 24 anos da vida util LFP.
    row = np.zeros(N_VAR_MILP)
    for s in SEASON_NAMES:
        row[IDX_MILP[f"E_bat_s_{s}"]] = 1.0
    row[IDX_MILP["x_BAT"]] = -ciclos_ano_total * DoD
    A.append(row); b.append(0.0)

    # R7 (Big-M): sum_s E_dsl_s <= max_dsl_anual * y_dsl
    row = np.zeros(N_VAR_MILP)
    for s in SEASON_NAMES:
        row[IDX_MILP[f"E_dsl_{s}"]] = 1.0
    row[IDX_MILP["y_dsl"]] = -max_dsl_anual
    A.append(row); b.append(0.0)

    # R8 (carga minima — item 4): sum_s E_dsl_s >= E_dsl_min * y_dsl
    row = np.zeros(N_VAR_MILP)
    for s in SEASON_NAMES:
        row[IDX_MILP[f"E_dsl_{s}"]] = -1.0
    row[IDX_MILP["y_dsl"]] = E_dsl_min_anual
    A.append(row); b.append(0.0)

    # R9 (item 7 - indice de incerteza / backup mandatorio):
    # sum_s E_dsl_s >= alpha_incerteza * E_carga_anual
    # Garante que o motor cobre uma fracao minima da demanda como reserva
    # contra incerteza climatica/de demanda. Sem essa restricao, o MILP
    # sazonal tende a zerar diesel (frac_renov_LP=100%) mesmo quando o
    # despacho horario real precisa de ~12.5% de diesel para fechar
    # deficits horarios. Quando alpha_incerteza=0 a restricao e omitida
    # (fronteira teorica Pareto).
    if alpha_incerteza > 0.0:
        E_carga_anual = sum(coef.E_carga_por_estacao[s] for s in SEASON_NAMES)
        row = np.zeros(N_VAR_MILP)
        for s in SEASON_NAMES:
            row[IDX_MILP[f"E_dsl_{s}"]] = -1.0
        A.append(row); b.append(-alpha_incerteza * E_carga_anual)

    A_ub = np.array(A, dtype=float)
    b_ub = np.array(b, dtype=float)

    # Bounds
    max_bat_kWh = max(10.0 * coef.E_carga_kWh / HORAS_ANO, coef.E_noite_kWh)
    max_eol_kW = 5.0 if permitir_eolica else 0.0
    # Hidrocinetica: limitada a ~ pico*1.5 para nao sobre-dimensionar
    max_hid_kW = max(coef.pico_kW * 1.5, 5.0)
    lb = np.zeros(N_VAR_MILP)
    ub = np.full(N_VAR_MILP, np.inf)
    ub[IDX_MILP["x_FV"]] = coef.P_fv_max_kWp
    ub[IDX_MILP["x_BAT"]] = max_bat_kWh
    ub[IDX_MILP["x_EOL"]] = max_eol_kW
    ub[IDX_MILP["x_HID"]] = max_hid_kW
    ub[IDX_MILP["y_dsl"]] = 1.0
    # Fixa y_dsl = 1 quando ha indice de incerteza positivo (motor mandatorio)
    if alpha_incerteza > 0.0:
        lb[IDX_MILP["y_dsl"]] = 1.0
    for s in SEASON_NAMES:
        ub[IDX_MILP[f"E_fv_dir_{s}"]] = coef.E_dia_por_estacao[s]
        ub[IDX_MILP[f"E_bat_s_{s}"]] = coef.E_carga_por_estacao[s]
        ub[IDX_MILP[f"E_dsl_{s}"]] = max_dsl_anual

    return c, A_ub, b_ub, lb, ub, anuidade_dsl_fixa


def _adicionar_restricao_co2(A_ub: np.ndarray, b_ub: np.ndarray,
                              co2_max_ton: float, co2_g_kWh: float
                              ) -> tuple:
    """Adiciona restricao R9: sum_s (CO2_g_kWh * E_dsl_s) / 1e6 <= co2_max_ton.

    Usado pela analise Pareto c_ex x CO2 via epsilon-constraint method.

    Parameters
    ----------
    A_ub, b_ub : ndarray
        Restricoes atuais do MILP.
    co2_max_ton : float
        Limite superior de emissao anual (ton CO2/ano).
    co2_g_kWh : float
        Fator de emissao do diesel (g/kWh).

    Returns
    -------
    (A_ub_new, b_ub_new) : tuple of ndarray
        Restricoes ampliadas.
    """
    # Conversao: g_CO2 = co2_g_kWh * E_dsl_kWh
    #            ton_CO2 = g_CO2 / 1e6
    # Restricao: sum_s E_dsl_s * co2_g_kWh / 1e6 <= co2_max_ton
    fator = co2_g_kWh / 1e6
    row = np.zeros(N_VAR_MILP)
    for s in SEASON_NAMES:
        row[IDX_MILP[f"E_dsl_{s}"]] = fator
    A_ub_new = np.vstack([A_ub, row])
    b_ub_new = np.append(b_ub, co2_max_ton)
    return A_ub_new, b_ub_new


def otimizar_cenario(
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
    mapa_bsfc=None,
    alpha_incerteza: float = ALPHA_INCERTEZA_DEFAULT,
    **kwargs,   # retrocompatibilidade (ignora max_iter_bsfc, tol_load_frac)
) -> ResultadoOtimizacao:
    """Otimiza o sistema hibrido via MILP sazonal (HiGHS via scipy.milp).

    Implementa duas refinacoes alem do LP basico:

    * **Item 4** — Variavel binaria y_dsl com restricao de carga minima 30%:
      o diesel ou nao opera (y=0) ou opera em pelo menos 100h/ano em carga
      >= 30% (E_dsl_min = 0.3 * P_nom * 100h).
    * **Item 5** — Decomposicao em estacao umida (Dez-Mai) e seca (Jun-Nov)
      com restricoes proprias por estacao + R5 anual unica (ciclos x DoD).

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda (A/B/C) com perfil horario carga_kW_horaria.
    meteo : pd.DataFrame
        DataFrame TMY 8760h com colunas GHI_W_m2, T_amb_C, v_vento_10m_ms, mes.
    p_eco : ParametrosExergoEconomicos
        Parametros economicos (CAPEX, OM, taxa). Use modo_rio_negro() para
        flutuantes amazonicos.
    horizonte_anos : int, default 15
        Horizonte para CRFs e preco diesel efetivo.
    bsfc_g_kWh : float, default BSFC_PADRAO_G_KWH
        BSFC plena carga (do simulador 0D). Sera convertido a BSFC carga
        minima 30% via curva U.
    co2_g_kWh, nox_g_kWh, fuligem_g_kWh : float
        Emissoes especificas do diesel (g/kWh). Usadas no custo ambiental
        do MILP via custo_CO2_R_ton, custo_NOx_R_kg, custo_fuligem_R_kg.
    permitir_eolica : bool, default False
        Se False, x_EOL fixo em 0 (vento Manaus < 3 m/s nao e viavel).
    bonus_PR_fv : float, default BONUS_PR_FV_PADRAO
        Multiplicador PR do FV. Use 1.07 em modo Rio Negro (resfriamento agua).
    escalacao_diesel_aa : float, default 0.02
        Escalacao real do diesel (vs IPCA). Afeta preco efetivo do MILP.
    **kwargs
        Aceita max_iter_bsfc / tol_load_frac (deprecated — emite
        DeprecationWarning).

    Returns
    -------
    ResultadoOtimizacao
        Dataclass com kWp_FV, kWh_BAT, kW_EOL otimos; agregados anuais
        (E_fv_dir, E_bat_s, E_dsl); custo, c_ex, CAPEX, fracao_renovavel_lp;
        config_equivalente (C1..C14); detalhe_obj_R com binario y_dsl e
        E_dsl por estacao.

    Notes
    -----
    Argumentos antigos (max_iter_bsfc, tol_load_frac) sao aceitos via
    **kwargs por retrocompatibilidade mas nao tem mais efeito (emitem
    DeprecationWarning).
    """
    for kw in ("max_iter_bsfc", "tol_load_frac"):
        if kw in kwargs:
            warnings.warn(
                f"'{kw}' e deprecated (era usado no refinamento iterativo do "
                f"LP continuo). O MILP+sazonal usa LOAD_FRAC_DIESEL_MIN como "
                f"ponto fixo. Argumento ignorado.",
                DeprecationWarning, stacklevel=2)
    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                   bonus_PR_fv=bonus_PR_fv,
                                   load_frac_dsl=LOAD_FRAC_DIESEL_MIN,
                                   mapa_bsfc=mapa_bsfc)
    c, A_ub, b_ub, lb, ub, anuidade_fixa = _construir_milp(
        coef, p_eco, horizonte_anos,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, permitir_eolica,
        escalacao_diesel_aa=escalacao_diesel_aa,
        alpha_incerteza=alpha_incerteza)

    # Integralidade: 0 = continuo, 1 = inteiro/binario
    integrality = np.zeros(N_VAR_MILP, dtype=int)
    integrality[IDX_MILP["y_dsl"]] = 1

    res = milp(c=c,
               constraints=LinearConstraint(A_ub, -np.inf, b_ub),
               bounds=Bounds(lb, ub),
               integrality=integrality)

    if not res.success:
        msg = getattr(res, "message", "MILP failed")
        return ResultadoOtimizacao(
            cenario=cen.codigo, horizonte_anos=horizonte_anos,
            kWp_FV=0.0, kWh_BAT=0.0, kW_EOL=0.0, horas_diesel_ano=0.0,
            E_fv_direto_kWh=0.0, E_fv_para_bat_kWh=0.0, E_eol_util_kWh=0.0,
            E_bat_saida_kWh=0.0, E_diesel_kWh=0.0,
            custo_anual_otimo_R=0.0, c_ex_implicito_R_kWh=0.0,
            CAPEX_otimo_R=0.0, fracao_renovavel_lp=0.0,
            status=f"FAIL: {msg}",
        )

    x = res.x
    x_fv = float(x[IDX_MILP["x_FV"]])
    x_bat = float(x[IDX_MILP["x_BAT"]])
    x_eol = float(x[IDX_MILP["x_EOL"]])
    x_hid = float(x[IDX_MILP["x_HID"]])
    y_dsl_val = int(round(float(x[IDX_MILP["y_dsl"]])))
    # Agrega energias das duas estacoes
    E_fv_dir = sum(float(x[IDX_MILP[f"E_fv_dir_{s}"]]) for s in SEASON_NAMES)
    E_fv_bat = sum(float(x[IDX_MILP[f"E_fv_bat_{s}"]]) for s in SEASON_NAMES)
    E_eol = sum(float(x[IDX_MILP[f"E_eol_{s}"]]) for s in SEASON_NAMES)
    E_hid = sum(float(x[IDX_MILP[f"E_hid_{s}"]]) for s in SEASON_NAMES)
    E_bat_s = sum(float(x[IDX_MILP[f"E_bat_s_{s}"]]) for s in SEASON_NAMES)
    E_dsl = sum(float(x[IDX_MILP[f"E_dsl_{s}"]]) for s in SEASON_NAMES)
    custo_total = float(res.fun + anuidade_fixa)

    h_dsl = E_dsl / coef.P_diesel_ref_kW if coef.P_diesel_ref_kW > 0 else 0.0

    capex = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
             + x_bat * p_eco.capex_bateria_R_kWh_efetivo
             + x_eol * p_eco.capex_eolica_R_kW_efetivo
             + x_hid * p_eco.capex_hidro_R_kW_efetivo
             + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
    frac_renov = max(0.0, 1.0 - E_dsl / coef.E_carga_kWh)
    c_ex = custo_total / coef.E_carga_kWh if coef.E_carga_kWh > 0 else 0.0

    # Custo do diesel variavel: somado entre estacoes
    custo_dsl_var = sum(c[IDX_MILP[f"E_dsl_{s}"]] * float(x[IDX_MILP[f"E_dsl_{s}"]])
                        for s in SEASON_NAMES)
    detalhe = {
        "anuidade_FV": c[IDX_MILP["x_FV"]] * x_fv,
        "anuidade_BAT": c[IDX_MILP["x_BAT"]] * x_bat,
        "anuidade_EOL": c[IDX_MILP["x_EOL"]] * x_eol,
        "anuidade_HID": c[IDX_MILP["x_HID"]] * x_hid,
        "custo_DSL_variavel": custo_dsl_var,
        "y_dsl_binario": y_dsl_val,
        "E_dsl_umida_kWh": float(x[IDX_MILP["E_dsl_umida"]]),
        "E_dsl_seca_kWh": float(x[IDX_MILP["E_dsl_seca"]]),
        "anuidade_DSL_fixa": anuidade_fixa,
    }

    # Equivalente nomeada: identifica por quais variaveis o LP ativou
    tol = 1e-3
    tem_fv = x_fv > tol
    tem_bat = x_bat > tol
    tem_eol = x_eol > tol
    tem_hid = x_hid > tol
    tem_dsl = E_dsl > 1.0       # mais de 1 kWh/ano considera-se diesel ativo
    equiv = identificar_equivalente(tem_dsl, tem_fv, tem_bat, tem_eol, tem_hid)
    cfg_eq = equiv.codigo if equiv else ""
    cfg_eq_nome = equiv.nome if equiv else ""

    # Mix energetico (% da demanda anual E_carga suprida por cada fonte)
    # - FV: direto para carga + enviado para bateria (primaria em ambos casos)
    # - Eolica: energia eolica util diretamente consumida
    # - Bateria: apenas intermediario (soma nao fecha 100 porque bateria
    #   recicla energia FV que ja foi contabilizada)
    # - Diesel: geracao diesel direta
    E_total = coef.E_carga_kWh
    if E_total > 0:
        share_fv_pct = (E_fv_dir + E_fv_bat) / E_total * 100.0
        share_eol_pct = E_eol / E_total * 100.0
        share_hid_pct = E_hid / E_total * 100.0
        share_bat_pct = E_bat_s / E_total * 100.0
        share_diesel_pct = E_dsl / E_total * 100.0
    else:
        share_fv_pct = share_eol_pct = share_hid_pct = 0.0
        share_bat_pct = share_diesel_pct = 0.0

    return ResultadoOtimizacao(
        cenario=cen.codigo, horizonte_anos=horizonte_anos,
        kWp_FV=x_fv, kWh_BAT=x_bat, kW_EOL=x_eol, kW_HID=x_hid,
        horas_diesel_ano=h_dsl,
        E_fv_direto_kWh=E_fv_dir, E_fv_para_bat_kWh=E_fv_bat,
        E_eol_util_kWh=E_eol, E_hid_util_kWh=E_hid,
        E_bat_saida_kWh=E_bat_s,
        E_diesel_kWh=E_dsl,
        custo_anual_otimo_R=custo_total,
        c_ex_implicito_R_kWh=c_ex,
        CAPEX_otimo_R=capex,
        fracao_renovavel_lp=frac_renov,
        status="OK",
        detalhe_obj_R=detalhe,
        config_equivalente=cfg_eq,
        config_equivalente_nome=cfg_eq_nome,
        share_fv_pct=share_fv_pct,
        share_eol_pct=share_eol_pct,
        share_hid_pct=share_hid_pct,
        share_bat_pct=share_bat_pct,
        share_diesel_pct=share_diesel_pct,
    )


# ---------------------------------------------------------------------------
# Pos-otimo: verificacao horaria
# ---------------------------------------------------------------------------
def simular_pos_otimo(
    cen: Cenario, meteo: pd.DataFrame, otimo: ResultadoOtimizacao,
    p_eco: ParametrosExergoEconomicos, p_proj: ParametrosProjecao,
    baseline_diesel: Optional[dict] = None,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    mapa_bsfc=None,
):
    from fontes_renovaveis import ModeloHidrocinetica
    fv = ModeloFotovoltaico(pot_instalada_kWp=max(otimo.kWp_FV, 0.001),
                             bonus_PR=bonus_PR_fv)
    eol_kW = max(otimo.kW_EOL, 0.001)
    eolica = ModeloEolico(pot_nominal_kW=eol_kW,
                          altura_hub_m=cen.altura_hub_eolico_m)
    bat_kWh = max(otimo.kWh_BAT, 0.001)
    bateria = ModeloBateria(capacidade_kWh=bat_kWh)
    pico = cen.pico_kW
    diesel = ModeloGeradorDiesel(pot_nominal_kW=max(pico * 1.5, 3.0),
                                 BSFC_g_kWh=bsfc_g_kWh,
                                 mapa_bsfc=mapa_bsfc)
    hid_kW = max(otimo.kW_HID, 0.001)
    hidro = ModeloHidrocinetica(pot_nominal_kW=hid_kW)

    # Estrategia de despacho = equivalente identificada pelo LP (C1..C14).
    # Se o LP nao encontrou equivalente (ex.: todas as variaveis zeradas por
    # infeasibilidade marginal), recorre a C8 (DIESEL+FV+EOL+BAT), a config
    # mais completa entre as com diesel.
    cfg_despacho = otimo.config_equivalente or "C8"

    r = simular_despacho(cfg_despacho, cen, meteo, fv, eolica,
                         bateria, diesel, ano_operacao=1, hidro=hidro)

    # ── Validacao LP vs Dispatch ──────────────────────────────────────
    # Verifica se a previsao do MILP (E_dsl, frac_renov, share_FV) e
    # consistente com a simulacao horaria. Divergencias > 5% indicam que
    # o LP agregado nao captura corretamente o acoplamento temporal.
    frac_renov_lp = otimo.fracao_renovavel_lp
    frac_renov_real = r.fracao_renovavel
    if abs(frac_renov_lp - frac_renov_real) > 0.05:
        warnings.warn(
            f"[{cen.codigo}] LP prevista frac_renov={frac_renov_lp*100:.1f}% "
            f"vs dispatch real {frac_renov_real*100:.1f}% — divergencia >5%. "
            f"Possivel deficit nao capturado pelo LP agregado.",
            stacklevel=2)
    if otimo.E_diesel_kWh < 1.0 and r.energia_diesel_kWh > 100.0:
        warnings.warn(
            f"[{cen.codigo}] LP zerou diesel (E_dsl={otimo.E_diesel_kWh:.0f} kWh) "
            f"mas dispatch usou {r.energia_diesel_kWh:.0f} kWh. "
            f"Estrategia '{cfg_despacho}' inclui diesel?",
            stacklevel=2)

    # Analise exergoeconomica ANTES do rename (o analisador usa o codigo
    # original para identificar quais fontes estao ativas). Renomear antes
    # da analise quebraria o lookup booleano.
    a = analisar_sistema(r, cen, fv, eolica, bateria, diesel, p_eco,
                         co2_g_kWh, nox_g_kWh, fuligem_g_kWh, hidro=hidro)
    # Renomeia para C15 (apenas rotulos externos)
    r.configuracao = NOME_CONFIG_OTIMA
    r.codigo_config = CODIGO_CONFIG_OTIMA
    a.configuracao = NOME_CONFIG_OTIMA
    a.codigo_config = CODIGO_CONFIG_OTIMA

    df = projetar_configuracao(cfg_despacho, cen, meteo, fv, eolica,
                               bat_kWh, diesel, p_eco, p_proj,
                               co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
                               baseline_diesel=baseline_diesel,
                               hidro=hidro)
    df.attrs["configuracao"] = NOME_CONFIG_OTIMA
    df.attrs["codigo_config"] = CODIGO_CONFIG_OTIMA
    df.attrs["estrategia_despacho"] = cfg_despacho
    df.attrs["config_equivalente"] = otimo.config_equivalente
    df.attrs["config_equivalente_nome"] = otimo.config_equivalente_nome
    return r, a, df


# ---------------------------------------------------------------------------
# Sensibilidade temporal
# ---------------------------------------------------------------------------
def sensibilidade_horizonte(
    cen: Cenario, meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizontes: List[int] = (10, 15, 25),
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    alpha_incerteza: float = ALPHA_INCERTEZA_DEFAULT,
) -> pd.DataFrame:
    linhas = []
    for h in horizontes:
        o = otimizar_cenario(cen, meteo, p_eco, horizonte_anos=h,
                             bsfc_g_kWh=bsfc_g_kWh,
                             co2_g_kWh=co2_g_kWh, nox_g_kWh=nox_g_kWh,
                             fuligem_g_kWh=fuligem_g_kWh,
                             bonus_PR_fv=bonus_PR_fv,
                             alpha_incerteza=alpha_incerteza)
        linhas.append({
            "cenario": cen.codigo,
            "horizonte_anos": h,
            "kWp_FV_otimo": o.kWp_FV,
            "kWh_BAT_otimo": o.kWh_BAT,
            "kW_EOL_otimo": o.kW_EOL,
            "horas_diesel_ano_otimo": o.horas_diesel_ano,
            "E_diesel_kWh_otimo": o.E_diesel_kWh,
            "custo_anual_R": o.custo_anual_otimo_R,
            "c_ex_implicito_R_kWh": o.c_ex_implicito_R_kWh,
            "CAPEX_R": o.CAPEX_otimo_R,
            "fracao_renovavel_lp": o.fracao_renovavel_lp,
            "status": o.status,
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Analise Pareto c_ex x CO2 (epsilon-constraint method)
# ---------------------------------------------------------------------------
def pareto_c_ex_co2(
    cen: Cenario,
    meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    n_pontos: int = 15,
    co2_max_ton_ano: Optional[float] = None,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    mapa_bsfc=None,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    permitir_eolica: bool = False,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    escalacao_diesel_aa: float = 0.02,
    alpha_incerteza: float = 0.0,
) -> pd.DataFrame:
    """Fronteira de Pareto entre custo exergetico e emissao de CO2.

    Usa epsilon-constraint method: fixa um limite superior na emissao anual
    de CO2 e otimiza o c_ex sob essa restricao. Varre o limite de zero ate
    o valor do diesel puro para tracar a fronteira de Pareto.

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda (A/B/C).
    meteo : pd.DataFrame
        TMY 8760h.
    p_eco : ParametrosExergoEconomicos
        Parametros economicos (use modo_rio_negro em flutuantes amazonicos).
    n_pontos : int, default 15
        Numero de pontos na fronteira de Pareto.
    co2_max_ton_ano : float, optional
        Limite maximo do sweep (ton CO2/ano). Se None, usa o CO2 baseline
        (diesel puro suprindo 100% da demanda).
    horizonte_anos, bsfc_g_kWh, co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
    permitir_eolica, bonus_PR_fv, escalacao_diesel_aa : ver otimizar_cenario.

    Returns
    -------
    pd.DataFrame
        Pontos da fronteira com colunas:
        - co2_limite_ton_ano, co2_realizado_ton_ano
        - kWp_FV, kWh_BAT, kW_EOL, E_diesel_kWh
        - custo_anual_R, c_ex_R_kWh, CAPEX_R
        - fracao_renovavel_lp, status
    """
    # Computa CO2 baseline (diesel puro)
    if co2_max_ton_ano is None:
        co2_max_ton_ano = cen.consumo_anual_kWh * co2_g_kWh / 1e6

    # Gera grid de limites: de zero ao baseline
    limites_co2 = np.linspace(0.0, co2_max_ton_ano, n_pontos)

    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                   bonus_PR_fv=bonus_PR_fv,
                                   load_frac_dsl=LOAD_FRAC_DIESEL_MIN,
                                   mapa_bsfc=mapa_bsfc)
    linhas = []
    for co2_lim in limites_co2:
        c, A_ub, b_ub, lb, ub, anuidade_fixa = _construir_milp(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh, permitir_eolica,
            escalacao_diesel_aa=escalacao_diesel_aa,
            alpha_incerteza=alpha_incerteza)
        # Adiciona restricao R9 de CO2
        A_ub, b_ub = _adicionar_restricao_co2(A_ub, b_ub, co2_lim, co2_g_kWh)

        integrality = np.zeros(N_VAR_MILP, dtype=int)
        integrality[IDX_MILP["y_dsl"]] = 1

        res = milp(c=c,
                   constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                   bounds=Bounds(lb, ub),
                   integrality=integrality)

        if res.success:
            x = res.x
            E_dsl_total = sum(float(x[IDX_MILP[f"E_dsl_{s}"]]) for s in SEASON_NAMES)
            co2_real = E_dsl_total * co2_g_kWh / 1e6
            custo_total = float(res.fun + anuidade_fixa)
            c_ex = custo_total / coef.E_carga_kWh if coef.E_carga_kWh > 0 else 0.0
            x_fv = float(x[IDX_MILP["x_FV"]])
            x_bat = float(x[IDX_MILP["x_BAT"]])
            x_eol = float(x[IDX_MILP["x_EOL"]])
            capex = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                     + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                     + x_eol * p_eco.capex_eolica_R_kW_efetivo
                     + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
            frac_renov = max(0.0, 1.0 - E_dsl_total / coef.E_carga_kWh)
            linhas.append({
                "cenario": cen.codigo,
                "co2_limite_ton_ano": co2_lim,
                "co2_realizado_ton_ano": co2_real,
                "kWp_FV": x_fv,
                "kWh_BAT": x_bat,
                "kW_EOL": x_eol,
                "E_diesel_kWh": E_dsl_total,
                "custo_anual_R": custo_total,
                "c_ex_R_kWh": c_ex,
                "CAPEX_R": capex,
                "fracao_renovavel_lp": frac_renov,
                "status": "OK",
            })
        else:
            linhas.append({
                "cenario": cen.codigo,
                "co2_limite_ton_ano": co2_lim,
                "co2_realizado_ton_ano": np.nan,
                "kWp_FV": np.nan, "kWh_BAT": np.nan, "kW_EOL": np.nan,
                "E_diesel_kWh": np.nan,
                "custo_anual_R": np.nan, "c_ex_R_kWh": np.nan, "CAPEX_R": np.nan,
                "fracao_renovavel_lp": np.nan,
                "status": f"FAIL: {getattr(res, 'message', '?')}",
            })

    return pd.DataFrame(linhas)


def _adicionar_restricao_capex(A_ub: np.ndarray, b_ub: np.ndarray,
                                capex_max_R: float,
                                p_eco: ParametrosExergoEconomicos,
                                coef: CoeficientesFisicos) -> tuple:
    """Adiciona restricao R10: CAPEX_total <= capex_max_R.

    CAPEX = x_FV*1000*capex_fv_R_Wp + x_BAT*capex_bateria + x_EOL*capex_eolica
           + (capex_diesel_fixo).
    """
    row = np.zeros(N_VAR_MILP)
    row[IDX_MILP["x_FV"]] = 1000.0 * p_eco.capex_fv_R_Wp_efetivo
    row[IDX_MILP["x_BAT"]] = p_eco.capex_bateria_R_kWh_efetivo
    row[IDX_MILP["x_EOL"]] = p_eco.capex_eolica_R_kW_efetivo
    # CAPEX diesel e fixo (P_nom * capex_diesel_R_kW) e ja contado no
    # anuidade_dsl_fixa, mas para a restricao total subtraimos do limite
    capex_diesel_fixo = coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo
    capex_max_renov = capex_max_R - capex_diesel_fixo
    A_ub_new = np.vstack([A_ub, row])
    b_ub_new = np.append(b_ub, capex_max_renov)
    return A_ub_new, b_ub_new


def pareto_capex_co2(
    cen: Cenario,
    meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    n_pontos: int = 15,
    capex_min_R: Optional[float] = None,
    capex_max_R: Optional[float] = None,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    mapa_bsfc=None,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    permitir_eolica: bool = False,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    escalacao_diesel_aa: float = 0.02,
    alpha_incerteza: float = 0.0,
) -> pd.DataFrame:
    """Fronteira Pareto entre CAPEX inicial e emissao de CO2.

    Mostra o trade-off real: com menos capital, o LP e forcado a usar mais
    diesel (mais CO2). Com mais capital, pode investir em FV+BAT e zerar o
    diesel.

    Parameters
    ----------
    cen, meteo, p_eco : ver pareto_c_ex_co2.
    n_pontos : int, default 15
        Numero de pontos na fronteira.
    capex_min_R : float, optional
        CAPEX minimo do sweep (R$). Se None, usa apenas o CAPEX do diesel
        (zero capital adicional para renovaveis).
    capex_max_R : float, optional
        CAPEX maximo. Se None, usa 1.5x o CAPEX otimo irrestrito.

    Returns
    -------
    pd.DataFrame
        Pontos da fronteira com colunas:
        - capex_limite_R, capex_realizado_R
        - co2_realizado_ton_ano
        - kWp_FV, kWh_BAT, E_diesel_kWh, fracao_renovavel_lp
        - custo_anual_R, c_ex_R_kWh
    """
    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                   bonus_PR_fv=bonus_PR_fv,
                                   load_frac_dsl=LOAD_FRAC_DIESEL_MIN,
                                   mapa_bsfc=mapa_bsfc)

    # Calcula CAPEX otimo irrestrito para definir capex_max
    if capex_max_R is None:
        c, A_ub, b_ub, lb, ub, anuidade_fixa = _construir_milp(
            coef, p_eco, horizonte_anos, co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica, escalacao_diesel_aa,
            alpha_incerteza=alpha_incerteza)
        integrality = np.zeros(N_VAR_MILP, dtype=int)
        integrality[IDX_MILP["y_dsl"]] = 1
        res = milp(c=c, constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                   bounds=Bounds(lb, ub), integrality=integrality)
        if res.success:
            x_fv = float(res.x[IDX_MILP["x_FV"]])
            x_bat = float(res.x[IDX_MILP["x_BAT"]])
            x_eol = float(res.x[IDX_MILP["x_EOL"]])
            capex_otimo = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                           + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                           + x_eol * p_eco.capex_eolica_R_kW_efetivo
                           + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
            capex_max_R = 1.3 * capex_otimo
        else:
            capex_max_R = 100000.0

    if capex_min_R is None:
        # CAPEX so do diesel fixo (zero renovaveis)
        capex_min_R = coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo

    limites_capex = np.linspace(capex_min_R, capex_max_R, n_pontos)

    linhas = []
    for cap_lim in limites_capex:
        c, A_ub, b_ub, lb, ub, anuidade_fixa = _construir_milp(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh, permitir_eolica,
            escalacao_diesel_aa=escalacao_diesel_aa,
            alpha_incerteza=alpha_incerteza)
        A_ub, b_ub = _adicionar_restricao_capex(A_ub, b_ub, cap_lim, p_eco, coef)

        integrality = np.zeros(N_VAR_MILP, dtype=int)
        integrality[IDX_MILP["y_dsl"]] = 1
        res = milp(c=c, constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                   bounds=Bounds(lb, ub), integrality=integrality)

        if res.success:
            x = res.x
            x_fv = float(x[IDX_MILP["x_FV"]])
            x_bat = float(x[IDX_MILP["x_BAT"]])
            x_eol = float(x[IDX_MILP["x_EOL"]])
            E_dsl = sum(float(x[IDX_MILP[f"E_dsl_{s}"]]) for s in SEASON_NAMES)
            co2_real = E_dsl * co2_g_kWh / 1e6
            capex_real = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                          + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                          + x_eol * p_eco.capex_eolica_R_kW_efetivo
                          + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
            custo_total = float(res.fun + anuidade_fixa)
            c_ex = custo_total / coef.E_carga_kWh if coef.E_carga_kWh > 0 else 0.0
            frac_renov = max(0.0, 1.0 - E_dsl / coef.E_carga_kWh)
            linhas.append({
                "cenario": cen.codigo,
                "capex_limite_R": cap_lim,
                "capex_realizado_R": capex_real,
                "co2_realizado_ton_ano": co2_real,
                "kWp_FV": x_fv,
                "kWh_BAT": x_bat,
                "kW_EOL": x_eol,
                "E_diesel_kWh": E_dsl,
                "custo_anual_R": custo_total,
                "c_ex_R_kWh": c_ex,
                "fracao_renovavel_lp": frac_renov,
                "status": "OK",
            })
        else:
            linhas.append({
                "cenario": cen.codigo,
                "capex_limite_R": cap_lim,
                "capex_realizado_R": np.nan,
                "co2_realizado_ton_ano": np.nan,
                "kWp_FV": np.nan, "kWh_BAT": np.nan, "kW_EOL": np.nan,
                "E_diesel_kWh": np.nan, "custo_anual_R": np.nan,
                "c_ex_R_kWh": np.nan, "fracao_renovavel_lp": np.nan,
                "status": f"FAIL: {getattr(res, 'message', '?')}",
            })

    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------
@dataclass
class ResultadoPipelineOtimizacao:
    otimos_por_cenario: Dict[str, ResultadoOtimizacao]
    despacho_c15: Dict[str, object]
    analise_c15: Dict[str, AnaliseExergoEconomicaHibrido]
    projecao_c15: Dict[str, pd.DataFrame]
    tabela_sensibilidade: pd.DataFrame
    # Aliases legados (mantem C6 como compatibilidade temporaria)
    @property
    def despacho_c6(self):
        return self.despacho_c15

    @property
    def analise_c6(self):
        return self.analise_c15

    @property
    def projecao_c6(self):
        return self.projecao_c15


def rodar_pipeline_otimizacao(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos, p_proj: ParametrosProjecao,
    baselines_diesel: Optional[Dict[str, dict]] = None,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    horizontes_sens: List[int] = (10, 15, 25),
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    mapa_bsfc=None,
    alpha_incerteza: float = ALPHA_INCERTEZA_DEFAULT,
) -> ResultadoPipelineOtimizacao:
    otimos, desp, anal, proj, sens_rows = {}, {}, {}, {}, []
    for cod, cen in cenarios.items():
        o = otimizar_cenario(cen, meteo, p_eco,
                             horizonte_anos=p_proj.vida_anos,
                             bsfc_g_kWh=bsfc_g_kWh,
                             co2_g_kWh=co2_g_kWh, nox_g_kWh=nox_g_kWh,
                             fuligem_g_kWh=fuligem_g_kWh,
                             bonus_PR_fv=bonus_PR_fv,
                             mapa_bsfc=mapa_bsfc,
                             alpha_incerteza=alpha_incerteza)
        otimos[cod] = o
        baseline_c = baselines_diesel.get(cod) if baselines_diesel else None
        r, a, df = simular_pos_otimo(cen, meteo, o, p_eco, p_proj,
                                     baseline_diesel=baseline_c,
                                     bsfc_g_kWh=bsfc_g_kWh,
                                     co2_g_kWh=co2_g_kWh, nox_g_kWh=nox_g_kWh,
                                     fuligem_g_kWh=fuligem_g_kWh,
                                     bonus_PR_fv=bonus_PR_fv,
                                     mapa_bsfc=mapa_bsfc)
        desp[cod] = r; anal[cod] = a; proj[cod] = df
        sens = sensibilidade_horizonte(cen, meteo, p_eco,
                                       horizontes=horizontes_sens,
                                       bsfc_g_kWh=bsfc_g_kWh,
                                       co2_g_kWh=co2_g_kWh, nox_g_kWh=nox_g_kWh,
                                       fuligem_g_kWh=fuligem_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv,
                                       alpha_incerteza=alpha_incerteza)
        sens_rows.append(sens)
    tabela_sens = pd.concat(sens_rows, ignore_index=True)
    return ResultadoPipelineOtimizacao(
        otimos_por_cenario=otimos, despacho_c15=desp, analise_c15=anal,
        projecao_c15=proj, tabela_sensibilidade=tabela_sens,
    )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from cenarios import construir_cenarios
    from meteorologia import gerar_tmy_manaus

    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p_eco = ParametrosExergoEconomicos()
    p_proj = ParametrosProjecao()

    print("=== Otimizacao LP (horizonte 15 a) ===")
    baselines = {}
    for cod, cen in cenarios.items():
        sys = construir_sistema_padrao(cen, bsfc_g_kWh=218.4)
        baselines[cod] = calcular_baseline_diesel(cen, meteo, sys["diesel"],
                                                  p_eco, p_proj)

    pip = rodar_pipeline_otimizacao(cenarios, meteo, p_eco, p_proj,
                                    baselines_diesel=baselines)
    for cod, o in pip.otimos_por_cenario.items():
        print(f"\nCenario {cod}: status={o.status}")
        print(f"  LP:    FV={o.kWp_FV:.2f} kWp | BAT={o.kWh_BAT:.2f} kWh | "
              f"EOL={o.kW_EOL:.2f} kW | h_dsl={o.horas_diesel_ano:.0f} h | "
              f"E_dsl={o.E_diesel_kWh:.0f} kWh")
        print(f"  LP equivalente: {o.config_equivalente} ({o.config_equivalente_nome})")
        print(f"  LP custo_anual=R${o.custo_anual_otimo_R:,.0f} | "
              f"c_ex={o.c_ex_implicito_R_kWh:.3f} R$/kWh | "
              f"CAPEX=R${o.CAPEX_otimo_R:,.0f} | "
              f"frac_renov_LP={o.fracao_renovavel_lp*100:.1f}%")
        a = pip.analise_c15[cod]
        df = pip.projecao_c15[cod]
        r = pip.despacho_c15[cod]
        print(f"  POS-OTIMO ({df.attrs['estrategia_despacho']}): "
              f"c_ex_real={a.custo_exergia_global_R_por_kWh:.3f} | "
              f"eta_ex={a.eficiencia_exergetica_global*100:.1f}% | "
              f"frac_renov={r.fracao_renovavel*100:.1f}% | "
              f"VPL={df.attrs['VPL_final']/1000:.1f}k | "
              f"pbk={df.attrs.get('payback_simples','n/a')}")

    print("\n=== Sensibilidade temporal (10/15/25 a) ===")
    print(pip.tabela_sensibilidade.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
