"""otimizacao_integrada.py - MILP integrado de microgrid (refinado)

Formulacao MILP UNIFICADA que combina, num unico problema:
    - Dimensionamento de capacidades (FV, BAT, EOL, HID; diesel fixo por pico);
    - Despacho horario por hora t e cenario climatico s;
    - Cenarios estocasticos S1-S4 com probabilidades (NAO confundir com
      configuracoes C1-C30 nem com cenarios de demanda A/B/C);
    - Unit commitment do motor (u_dsl, start_dsl, P_dsl_min/max);
    - Dinamica de SOC da bateria (carga/descarga exclusivas, ciclicidade);
    - ENS penalizado (alto mas finito);
    - Custo de standby do diesel (CAPEX + OM mesmo se nao usado).

Cenarios de DEMANDA (independente):  A/B/C   (posto, ribeirinha, restaurante)
Cenarios CLIMATICOS (estocasticos):  S1-S4   (cheia/seca x nublado/sol)
Configuracoes TECNOLOGICAS (fixas):  C1-C30  (combinacoes booleanas de fontes)
Solucao otima:                       config_otima = C15 (marcador),
                                      config_equivalente = C1..C31 (topologia real)

Por que essa formulacao e superior ao MILP sazonal antigo:
  1. Captura acoplamento intra-dia FV-bateria (SOC dinamico hora a hora);
  2. Unit commitment realistico do motor;
  3. Cenarios estocasticos => robustez a incerteza climatica;
  4. ENS penalizado => modelo descobre confiabilidade ao inves de impor R9;
  5. Bateria modelada como armazenamento (nao fonte primaria) com rastreabilidade.

Solver: scipy.optimize.milp + HiGHS branch-and-bound.

NOTA: O LCOE retornado e o LCOE ANUAL REPRESENTATIVO (custo_anual / demanda
atendida no ano representativo). Para LCOE de 15 anos com degradacao e
substituicoes, use o modulo `progressao_linear`.

NOTA SOBRE MODOS: Atualmente o MILP integrado usa CAPACIDADES CONTINUAS.
A versao discreta por catalogo permanece em `otimizacao_discreta.py`.

Author: Gabriel Queiroz Rego / TCC UEA 2026
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from cenarios import Cenario
from exergoeconomia import ParametrosExergoEconomicos, fator_recuperacao_capital
from fontes_renovaveis import (BAT_DOD_MAX, BAT_ETA_ROUND_TRIP,
                               BSFC_PADRAO_G_KWH, BONUS_PR_FV_PADRAO,
                               ModeloFotovoltaico, ModeloEolico,
                               ModeloHidrocinetica)


# ============================================================================
# UTILITARIOS DE LIMPEZA NUMERICA
# ============================================================================
# Solvers MILP retornam valores como -1e-13, -0.0, etc. Esses ruidos podem
# aparecer como "-0.0" nos CSVs, o que polui a interpretacao. Aplicamos
# limpeza ANTES de exportar.

def limpar_ruido_valor(x: float, tol: float = 1e-9) -> float:
    """Zera valores absolutos menores que tol."""
    try:
        if abs(float(x)) < tol:
            return 0.0
    except (TypeError, ValueError):
        return x
    return float(x)


def limpar_ruido_dataframe(df: pd.DataFrame, tol: float = 1e-9,
                            tol_pct: float = 1e-7) -> pd.DataFrame:
    """Aplica limpeza numerica a DataFrame antes de exportar.

    - Valores absolutos < tol viram 0.0;
    - Colunas com '_pct' no nome usam tolerancia tol_pct (mais permissiva);
    - Tipos nao-numericos sao preservados.
    """
    import numpy as np
    df_out = df.copy()
    for col in df_out.columns:
        if df_out[col].dtype.kind not in 'fc':
            continue  # nao numerico
        threshold = tol_pct if '_pct' in col.lower() else tol
        df_out[col] = df_out[col].where(
            np.abs(df_out[col]) >= threshold, 0.0
        )
        # Forca remocao de -0.0 (que sobrevive ao where)
        df_out[col] = df_out[col].apply(lambda v: 0.0 if v == 0.0 else v)
    return df_out


# ============================================================================
# 1. CONSTANTES E CENARIOS CLIMATICOS REPRESENTATIVOS
# ============================================================================

HORAS_DIA = 24
DT_HORA = 1.0
DIAS_POR_ANO = 365.0

# ------ CENARIOS CLIMATICOS ESTOCASTICOS (S1-S4) ------
# IMPORTANTE: nao usar prefixo "C" para nao confundir com configuracoes C1-C30.
# Cenarios climaticos sao DADO DE ENTRADA, nao escolhidos pelo solver.
#
# Os valores S1-S4 abaixo sao CENARIOS SINTETICOS REPRESENTATIVOS do regime
# climatico do Rio Negro/Manaus. Nao sao amostras estatisticas do TMY 8760h
# (esse e usado pelo LP horario gold standard, ver otimizacao_horaria.py).
#
# Como foram escolhidos:
#  - GHI_CENARIO_KWH_M2_DIA: pisos (S1=3.8) e tetos (S4=6.0) da faixa esperada
#    em Manaus pelo NASA POWER, separados em dias "nublados" vs "ensolarados".
#  - WIND_CENARIO_MS: faixa 2-3.2 m/s, todos abaixo ou no limite do cut-in
#    (3 m/s) do ModeloEolico - reflete o vento baixo tipico de Manaus.
#  - RIO_CENARIO_MS: 0.85 m/s (seca) e 1.40 m/s (cheia), conforme regime
#    hidrologico do Rio Negro com amplitude sazonal de ~10m.
#  - DEMANDA_MULT_CENARIO: variacoes pequenas (+0 a +10%) para capturar
#    incerteza de demanda residencial/comercial sem dominar a otimizacao.
#  - PROB_CENARIO_CLIMATICO: 30/20/20/30 = mais peso aos cenarios "puros"
#    (cheia+nublado, seca+ensolarado) que sao a maior parte do ano em Manaus.
#
# LIMITACAO conhecida: estes 4 cenarios sao uma DISCRETIZACAO GROSSEIRA do
# espaco climatico. Para uma derivacao formal a partir do TMY (clustering ou
# k-means no GHI/wind/rio + frequencias historicas), ver TODO no item 4 do
# checklist - decisao de manter sinteticos para a defesa porque (a) confluem
# com o LP horario 8760h (gold standard), (b) confiabilidade vem da R8b
# (diesel min) + cenarios criticos (ENS=0 emerge naturalmente, ENS_PENALTY
# serve como margem de seguranca - ver item 12 do checklist), (c)
# sensibilidade ao alpha_r9 confirma resiliencia.
CENARIOS_CLIMATICOS = ["S1", "S2", "S3", "S4"]

LABEL_CENARIO_CLIMATICO = {
    "S1": "Cheia / Nublado",
    "S2": "Cheia / Ensolarado",
    "S3": "Seca / Nublado",
    "S4": "Seca / Ensolarado",
}

# Probabilidades dos cenarios (refletem distribuicao climatica do Rio Negro)
# Origem: frequencias aproximadas dos meses de cheia (Dez-Mai, 6 meses) e
# seca (Jun-Nov, 6 meses) ponderadas pela cobertura de nuvens tipica.
PROB_CENARIO_CLIMATICO = {
    "S1": 0.30,  # cheia + nublado (estacao umida tipica)
    "S2": 0.20,  # cheia + ensolarado (transicao)
    "S3": 0.20,  # seca + nublado (transicao)
    "S4": 0.30,  # seca + ensolarado (estacao seca tipica)
}

# Multiplicador sobre o perfil base de demanda por cenario
# Incertezas tipicas de carga residencial/comercial: +0 a +10%
DEMANDA_MULT_CENARIO = {
    "S1": 1.05,
    "S2": 1.00,
    "S3": 1.10,
    "S4": 1.05,
}

# GHI medio diario (kWh/m2/dia) por cenario climatico
# Faixa NASA POWER para Manaus: 3.5-6.5 kWh/m2/dia (mediana ~4.7)
GHI_CENARIO_KWH_M2_DIA = {
    "S1": 3.80,
    "S2": 5.00,
    "S3": 4.50,
    "S4": 6.00,
}

# Velocidade media do vento a 10m por cenario (m/s) - Manaus tem vento baixo
# Faixa NASA POWER: 1.5-3.5 m/s; ModeloEolico tem cut-in em 3 m/s.
WIND_CENARIO_MS = {
    "S1": 2.2,
    "S2": 2.0,
    "S3": 3.0,
    "S4": 3.2,
}

# Velocidade media do rio por cenario (m/s) - Smart Free Stream
# Cenarios de cheia tem vazao maior; seca tem vazao menor.
# Faixa observada Rio Negro: 0.7-1.5 m/s.
RIO_CENARIO_MS = {
    "S1": 1.40,
    "S2": 1.40,
    "S3": 0.85,
    "S4": 0.85,
}

# Temperatura ambiente Manaus (degC) - constante 28C para simplificar
T_AMB_C = 28.0

# Perfil normalizado de GHI ao longo do dia (curva sino centrada no meio-dia).
# Soma = 1, representa a fracao do GHI diario que chega em cada hora.
SOLAR_SHAPE_24H = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.05, 0.20, 0.45, 0.65, 0.85, 0.95,
    1.00, 0.95, 0.85, 0.70, 0.50, 0.30,
    0.10, 0.0, 0.0, 0.0, 0.0, 0.0,
], dtype=float)
SOLAR_SHAPE_24H = SOLAR_SHAPE_24H / SOLAR_SHAPE_24H.sum()

# Nota sobre logging (item 14 do checklist): mantemos print() condicional em
# verbose=True em vez de logging estruturado. Razao: os ~30 prints sao todos
# opt-in (verbose=False por default) e o codigo nao tem dependencia externa
# de log nivel/handler. Para integracao com pipelines maiores, basta capturar
# o stdout ou ativar verbose; nao justifica refatoracao para logging por enquanto.

# Penalidades e custos
# ENS_PENALTY_R_KWH = 100k: penalidade alta para garantir confiabilidade.
# Diagnostico (item 12 do checklist): variar ENS_PENALTY de 1k a 1M R$/kWh
# NAO altera o otimo - ENS=0 em A/B/C porque a restricao R8b (diesel min) +
# cenarios estocasticos + capacidades dimensionadas suficientemente garantem
# atendimento mesmo nos cenarios criticos. O ENS_PENALTY funciona aqui como
# "ultimo recurso" se o solver nao conseguir atender por algum motivo
# numerico. Valor 100k mantido como margem de seguranca conservadora.
ENS_PENALTY_R_KWH = 100_000.0
EPSILON_FLOW = 1e-6
CUSTO_PARTIDA_DIESEL_R = 100.0
CUSTO_MANUTENCAO_DSL_R_H = 3.5

# Bateria (alinhado com fontes_renovaveis.ModeloBateria)
ETA_CH = float(BAT_ETA_ROUND_TRIP) ** 0.5
ETA_DIS = float(BAT_ETA_ROUND_TRIP) ** 0.5
SOC_MIN_FRAC = 1.0 - float(BAT_DOD_MAX)
SOC_MAX_FRAC = 1.0
SOC_INIT_FRAC = 0.50
C_RATE_CH = 0.5
C_RATE_DIS = 0.5

# Diesel - MOTOR DIESEL E A FONTE PRIMARIA DO SISTEMA
# Filosofia central do TCC (engenharia mecanica focada em motor):
# motor sempre ligado, renovaveis FV/BAT/EOL/HID complementam (reduzem
# consumo de combustivel sem substituir o motor).
LOAD_FRAC_DIESEL_MIN = 0.30   # carga minima fisica MWM D229-6
DIESEL_OVERSIZE_FACTOR = 1.0  # motor dimensionado pelo pico (nao backup)

# === MODO PRINCIPAL (combustivel minimo) vs SENSIBILIDADE (motor sempre ON) ===
# MODO PRINCIPAL (default):
#   - MOTOR_OBRIGATORIO=True: diesel obrigatoriamente instalado
#   - MOTOR_SEMPRE_LIGADO=False: u_dsl[t,s] e variavel de decisao
#   - MINIMIZAR_COMBUSTIVEL=True: objetivo principal e minimizar consumo
#   - DIESEL_MIN_FRAC_DEMANDA=0.125: diesel cobre pelo menos 12,5% da demanda
#   - EPSILON_CAPEX_OBJETIVO=1e-4: CAPEX entra como desempate (nao domina)
# MODO SENSIBILIDADE (analise alternativa):
#   - MOTOR_SEMPRE_LIGADO=True forca u_dsl=1 em todas as horas
MOTOR_OBRIGATORIO = True
MOTOR_SEMPRE_LIGADO = False  # MODO PRINCIPAL: solver decide; True=sensibilidade
MINIMIZAR_COMBUSTIVEL = True
DIESEL_MIN_FRAC_DEMANDA = 0.125
DIESEL_MIN_HORAS_ANO = None  # None=nao impor; float=horas minimas/ano
EPSILON_CAPEX_OBJETIVO = 1e-4  # desempate pequeno quando minimizar combustivel
CAPEX_MAX_R = None  # None=sem limite; float=restricao de orcamento


# ============================================================================
# PERDAS ELETRICAS POR CAMINHO DE FLUXO
# ============================================================================
# Fatores de eficiencia eletrica por caminho (cabos, conexoes, conversores,
# transformador externo). Aplicados DIRETAMENTE no MILP quando
# USAR_PERDAS_NO_MILP=True, garantindo que o dimensionamento otimo considere
# a energia LIQUIDA entregue a carga e a bateria, NAO a energia bruta gerada.
#
# IMPORTANTE - NAO HA DUPLA CONTAGEM:
# - SOLAR_PR ja representa perdas internas do sistema FV (cabos DC, inversor,
#   temperatura, sombreamento). LOSS_FACTORS["solar_*"] cobre apenas cabos AC
#   externos pos-inversor.
# - ETA_CH e ETA_DIS ja sao usados na dinamica do SOC (R10). NAO sao reaplicados
#   como perdas externas.
# - Smart Free Stream (hidrocinetica): curva do fabricante e medida na saida
#   do gerador AC. LOSS_FACTORS["hydro_*"] cobre apenas cabos externos.
# - Eolica VAWT: cadeia gerador+retificador+inversor; LOSS_FACTORS["wind_*"]
#   cobre toda a cadeia ate o barramento AC.
# - Diesel: LOSS_FACTORS["motor_*"] cobre cabos e conexoes AC pos-alternador.
# - LOSS_FACTORS["battery_to_load"] = 1.00 porque ETA_DIS ja esta no SOC.
# - LOSS_FACTORS["transformer"] e aplicado SOMENTE se
#   USAR_PERDAS_TRANSFORMADOR=True, multiplicando o fator do caminho.
LOSS_FACTORS = {
    "solar_direct":     0.99,
    "solar_to_battery": 0.99,
    "hydro_direct":     0.97,
    "hydro_to_battery": 0.98,
    "wind_direct":      0.96,
    "wind_to_battery":  0.97,
    "motor_direct":     0.99,
    "motor_to_battery": 0.99,
    "battery_to_load":  1.00,  # ETA_DIS ja no SOC; nao reaplicar
    "transformer":      0.989,
}

USAR_PERDAS_NO_MILP = True            # padrao: perdas DENTRO do MILP
USAR_PERDAS_TRANSFORMADOR = False     # padrao: sem transformador externo
USAR_PERDAS_POS_PROCESSAMENTO = True  # padrao: reporta bruto/liquido/perdas


def _eta(caminho: str, usar_transformador: bool = False) -> float:
    """Fator de eficiencia eletrica do caminho, com transformador opcional.

    O transformador NAO e aplicado em:
    - 'battery_to_load' (ETA_DIS ja no SOC; permanece 1.00)
    - 'transformer' (a propria chave)
    Preferencia: transformador aplicado no caminho fonte -> carga.
    """
    base = LOSS_FACTORS[caminho]
    if usar_transformador and caminho not in ('battery_to_load', 'transformer'):
        base *= LOSS_FACTORS['transformer']
    return base


# ============================================================================
# 2. CONSTRUCAO DOS PERFIS REPRESENTATIVOS
# ============================================================================

@dataclass
class PerfisRepresentativos:
    """Perfis 24h por cenario climatico para um Cenario de demanda (A/B/C)."""
    carga: Dict[str, np.ndarray]      # kW por hora, por cenario
    yield_fv: Dict[str, np.ndarray]   # kWh/kWp por hora, por cenario
    yield_eol: Dict[str, np.ndarray]  # kWh/kW por hora, por cenario
    yield_hid: Dict[str, np.ndarray]  # kWh/kW por hora, por cenario
    demanda_total_esperada_kWh: float


def perfil_diario_medio_anual(cen: Cenario) -> np.ndarray:
    """Perfil diario representativo de carga (24 valores em kW).

    Usa a MEDIA DAS 8760 HORAS (365 dias x 24h), nao apenas os primeiros
    30 dias. Isso garante perfil sazonalmente neutro.
    """
    carga = cen.carga_kW_horaria
    # Se houver exatamente 8760 horas, reshape para (365, 24)
    if len(carga) == 8760:
        return carga.reshape(365, 24).mean(axis=0)
    # Fallback: media a cada 24h
    n_dias_completos = len(carga) // 24
    return carga[:n_dias_completos * 24].reshape(-1, 24).mean(axis=0)


def construir_perfis_representativos(
    cen: Cenario,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
) -> PerfisRepresentativos:
    """Gera perfis 24h por cenario climatico para um Cenario base.

    Estrategia:
      - Carga 24h: media ANUAL do perfil horario (365x24), ajustada por
        multiplicador do cenario climatico;
      - FV: ModeloFotovoltaico.potencia_horaria com GHI(s) * SOLAR_SHAPE_24H;
      - Eolica: ModeloEolico.potencia_horaria com v_vento constante 24h;
      - Hidrocinetica: ModeloHidrocinetica.potencia_horaria com v_rio constante 24h.

    O uso dos MODELOS FISICOS oficiais garante coerencia com o resto do
    projeto (despacho horario, exergoeconomia, projecao multi-ano).
    """
    forma_diaria_kW = perfil_diario_medio_anual(cen)  # 24 valores em kW

    # Instancia modelos fisicos com pot_nominal=1 (yield unitario)
    fv_unit = ModeloFotovoltaico(pot_instalada_kWp=1.0, bonus_PR=bonus_PR_fv)
    eol_unit = ModeloEolico(pot_nominal_kW=1.0,
                             altura_hub_m=cen.altura_hub_eolico_m)
    hid_unit = ModeloHidrocinetica(pot_nominal_kW=1.0)

    carga = {}
    yield_fv = {}
    yield_eol = {}
    yield_hid = {}

    for s in CENARIOS_CLIMATICOS:
        # Carga
        carga[s] = forma_diaria_kW * DEMANDA_MULT_CENARIO[s]

        # FV: converte GHI diario para perfil horario em W/m2
        # GHI_dia[kWh/m2/dia] * shape * 1000[Wh/kWh] / 1h = W/m2 horario
        ghi_w_m2 = SOLAR_SHAPE_24H * GHI_CENARIO_KWH_M2_DIA[s] * 1000.0
        T_amb = np.full(HORAS_DIA, T_AMB_C)
        # potencia_horaria retorna kW/kWp por hora, para pot_nominal=1
        yield_fv[s] = fv_unit.potencia_horaria(ghi_w_m2, T_amb, ano=1)

        # Eolica: velocidade constante 24h por cenario
        v_vento_24h = np.full(HORAS_DIA, WIND_CENARIO_MS[s])
        yield_eol[s] = eol_unit.potencia_horaria(v_vento_24h, ano=1)

        # Hidrocinetica: velocidade constante 24h por cenario (rio estavel intra-dia)
        v_rio_24h = np.full(HORAS_DIA, RIO_CENARIO_MS[s])
        yield_hid[s] = hid_unit.potencia_horaria(v_rio_24h, ano=1)

    demanda_esp = sum(PROB_CENARIO_CLIMATICO[s] * carga[s].sum() * DIAS_POR_ANO
                       for s in CENARIOS_CLIMATICOS)

    return PerfisRepresentativos(
        carga=carga, yield_fv=yield_fv, yield_eol=yield_eol,
        yield_hid=yield_hid, demanda_total_esperada_kWh=demanda_esp,
    )


# ============================================================================
# 3. INDEXACAO DAS VARIAVEIS NO VETOR DA MILP
# ============================================================================
# Vetor x:
#   [0..4]  capacidades: x_FV, x_BAT, x_EOL, x_HID, x_DSL
#   [5..]   blocos por cenario s: cada bloco = 24h x 21 vars/h

N_CAP = 5
N_VARS_PER_HOUR = 22

VAR_LABELS = [
    'P_dsl', 'u_dsl', 'start_dsl',
    'P_fv', 'P_eol', 'P_hid',
    'P_ch', 'P_dis', 'E_bat',
    'z_ch', 'z_dis',
    'ENS',
    'P_dsl_load', 'P_dsl_bat',
    'P_fv_load', 'P_fv_bat',
    'P_eol_load', 'P_eol_bat',
    'P_hid_load', 'P_hid_bat',
    'P_bat_load',
    'P_dsl_dump',  # excesso do motor (quando produz acima da carga + bat)
]
VAR_IDX = {label: i for i, label in enumerate(VAR_LABELS)}
BINARY_LOCAL_IDX = [VAR_IDX['u_dsl'], VAR_IDX['start_dsl'],
                    VAR_IDX['z_ch'], VAR_IDX['z_dis']]

IDX_X_FV = 0
IDX_X_BAT = 1
IDX_X_EOL = 2
IDX_X_HID = 3
IDX_X_DSL = 4
CAP_LABELS = ['x_FV', 'x_BAT', 'x_EOL', 'x_HID', 'x_DSL']


def _idx_hourly(s_idx: int, t: int, var_label: str) -> int:
    return N_CAP + s_idx * HORAS_DIA * N_VARS_PER_HOUR + t * N_VARS_PER_HOUR + VAR_IDX[var_label]


def _n_total_vars() -> int:
    return N_CAP + len(CENARIOS_CLIMATICOS) * HORAS_DIA * N_VARS_PER_HOUR


# ============================================================================
# 4. DATACLASS DE RESULTADO
# ============================================================================

@dataclass
class ParticipacaoFontes:
    """Decomposicao da origem da energia atendida (pos-processado).

    A bateria nao aparece como fonte primaria. A descarga da bateria e
    redistribuida proporcionalmente as fontes que a carregaram.
    """
    # Energia direta para a carga (kWh/ano)
    solar_direto_kWh: float = 0.0
    hidro_direto_kWh: float = 0.0
    eolica_direto_kWh: float = 0.0
    diesel_direto_kWh: float = 0.0

    # Energia enviada para a bateria (kWh/ano)
    solar_para_bateria_kWh: float = 0.0
    hidro_para_bateria_kWh: float = 0.0
    eolica_para_bateria_kWh: float = 0.0
    diesel_para_bateria_kWh: float = 0.0

    # Energia descarregada da bateria, redistribuida por fonte (kWh/ano)
    solar_via_bateria_kWh: float = 0.0
    hidro_via_bateria_kWh: float = 0.0
    eolica_via_bateria_kWh: float = 0.0
    diesel_via_bateria_kWh: float = 0.0

    # Totais primarios = direto + via bateria
    solar_total_primario_kWh: float = 0.0
    hidro_total_primario_kWh: float = 0.0
    eolica_total_primario_kWh: float = 0.0
    diesel_total_primario_kWh: float = 0.0

    # Bateria como caminho energetico (nao soma com primarios)
    carga_bateria_total_kWh: float = 0.0
    descarga_bateria_total_kWh: float = 0.0
    perdas_bateria_kWh: float = 0.0
    perdas_bateria_pct: float = 0.0
    bateria_caminho_pct_demanda: float = 0.0

    # Demanda e ENS
    demanda_total_kWh: float = 0.0
    demanda_atendida_kWh: float = 0.0
    ens_kWh: float = 0.0

    # Percentuais sobre demanda ATENDIDA
    solar_direto_pct_demanda: float = 0.0
    hidro_direto_pct_demanda: float = 0.0
    eolica_direto_pct_demanda: float = 0.0
    diesel_direto_pct_demanda: float = 0.0
    solar_via_bateria_pct_demanda: float = 0.0
    hidro_via_bateria_pct_demanda: float = 0.0
    eolica_via_bateria_pct_demanda: float = 0.0
    diesel_via_bateria_pct_demanda: float = 0.0
    solar_total_primario_pct_demanda: float = 0.0
    hidro_total_primario_pct_demanda: float = 0.0
    eolica_total_primario_pct_demanda: float = 0.0
    diesel_total_primario_pct_demanda: float = 0.0

    # Percentuais sobre carga da bateria
    solar_para_bateria_pct: float = 0.0
    hidro_para_bateria_pct: float = 0.0
    eolica_para_bateria_pct: float = 0.0
    diesel_para_bateria_pct: float = 0.0

    # Indicadores agregados
    renovavel_total_pct_demanda: float = 0.0
    diesel_total_pct_demanda: float = 0.0


@dataclass
class ResultadoIntegrado:
    """Resultado do MILP integrado: capacidades + despacho por cenario."""
    # Status e custos
    status: str
    custo_anual_total_R: float = 0.0
    capex_anualizado_R: float = 0.0
    capex_diesel_anualizado_R: float = 0.0  # standby (fixo, mesmo sem uso)
    opex_esperado_R: float = 0.0
    penalidade_ens_esperada_R: float = 0.0

    # Capacidades otimas
    kWp_FV: float = 0.0
    kWh_BAT: float = 0.0
    kW_EOL: float = 0.0
    kW_HID: float = 0.0
    kW_DSL: float = 0.0   # P_dsl_nom (fixo via bounds)
    kW_BAT_pot: float = 0.0

    # CAPEX por tecnologia (R$)
    capex_fv_R: float = 0.0
    capex_bat_R: float = 0.0
    capex_eol_R: float = 0.0
    capex_hid_R: float = 0.0
    capex_dsl_R: float = 0.0
    capex_total_R: float = 0.0

    # Diesel: instalado vs usado (semantica explicita)
    diesel_instalado_bool: bool = False
    diesel_usado_bool: bool = False
    backup_diesel_disponivel_bool: bool = False
    custo_standby_diesel_R_ano: float = 0.0

    # Metricas esperadas (ponderadas por probabilidade dos cenarios climaticos)
    LCOE_R_kWh: float = 0.0  # LCOE ANUAL REPRESENTATIVO (nao 15 anos)
    ENS_kWh_esperado: float = 0.0
    atendimento_pct: float = 0.0
    horas_diesel_esperadas: float = 0.0
    partidas_diesel_esperadas: float = 0.0
    consumo_diesel_L_esperado: float = 0.0
    demanda_anual_kWh: float = 0.0

    # Mix energetico (kWh/ano esperados)
    E_fv_kWh: float = 0.0
    E_eol_kWh: float = 0.0
    E_hid_kWh: float = 0.0
    E_bat_kWh: float = 0.0
    E_dsl_kWh: float = 0.0
    P_dump_kWh_ano: float = 0.0          # excesso de geracao descartado
    fracao_renovavel_energia: float = 0.0
    fracao_diesel_energia: float = 0.0   # diesel sobre energia gerada total

    # Perdas eletricas (kWh/ano esperados, brutas vs liquidas)
    perdas_eletricas_total_kWh: float = 0.0
    perdas_eletricas_pct_demanda: float = 0.0
    energia_bruta_total_kWh: float = 0.0
    energia_liquida_total_kWh: float = 0.0

    # Diesel: util vs dump (modo principal minimizar_combustivel)
    diesel_gerado_bruto_kWh: float = 0.0
    diesel_util_liquido_kWh: float = 0.0
    diesel_dump_kWh: float = 0.0
    diesel_dump_pct_diesel_gerado: float = 0.0
    litros_diesel_esperados: float = 0.0
    economia_combustivel_vs_diesel_puro_L_ano: float = 0.0
    economia_combustivel_pct: float = 0.0

    # SOC observado
    SOC_min_observado: float = 1.0
    SOC_max_observado: float = 0.0

    # Configuracao otima e equivalente
    # `config_otima` = sentinela "OTIMO" (NAO entry do catalogo);
    # `config_equivalente` = topologia fisica em C1..C30 (catalogo).
    config_otima: str = "OTIMO"        # marcador da solucao otima
    config_equivalente: str = ""       # C1-C30 mapeado por topologia
    config_equivalente_nome: str = ""

    # Cenario de demanda (A/B/C) - DADO DE ENTRADA
    cenario_demanda: str = ""

    # Despacho e resumos
    despacho: Optional[pd.DataFrame] = None
    resumo_cenarios: Optional[pd.DataFrame] = None
    resumo_esperado: Optional[Dict[str, float]] = None
    participacao: Optional[ParticipacaoFontes] = None

    # Parametros utilizados (para auditoria)
    permitir_eolica: bool = True
    motor_sempre_ligado: bool = False
    motor_obrigatorio: bool = True
    minimizar_combustivel: bool = True
    diesel_min_frac_demanda: float = 0.125
    diesel_min_horas_ano: Optional[float] = None
    epsilon_capex_objetivo: float = 1e-4
    capex_max_R: Optional[float] = None
    usar_perdas_no_milp: bool = True
    usar_perdas_transformador: bool = False
    use_r9_backup: bool = False
    alpha_r9: float = 0.0
    usar_restricao_ens_max: bool = False
    ens_max_frac: float = 0.0
    permitir_diesel_carregar_bateria: bool = False

    # Participacao das fontes por cenario climatico (S1-S4)
    participacao_por_cenario_climatico: Optional[Dict[str, 'ParticipacaoFontes']] = None


# ============================================================================
# 5. CONSTRUCAO DO MILP
# ============================================================================

def _construir_milp_integrado(
    cen: Cenario,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int,
    bsfc_g_kWh: float,
    co2_g_kWh: float,
    bonus_PR_fv: float,
    permitir_eolica: bool,
    use_r9_backup: bool,
    alpha_r9: float,
    usar_restricao_ens_max: bool,
    ens_max_frac: float,
    permitir_diesel_carregar_bateria: bool,
    motor_sempre_ligado: bool = False,
    usar_perdas_no_milp: bool = True,
    usar_perdas_transformador: bool = False,
    motor_obrigatorio: bool = True,
    minimizar_combustivel: bool = True,
    diesel_min_frac_demanda: float = 0.125,
    diesel_min_horas_ano: Optional[float] = None,
    epsilon_capex_objetivo: float = 1e-4,
    capex_max_R: Optional[float] = None,
    usar_bsfc_curva_U: bool = False,
    bsfc_load_frac_avaliacao: float = LOAD_FRAC_DIESEL_MIN,
) -> Tuple:
    """Constroi o MILP integrado. Retorna c, A_ub, b_ub, A_eq, b_eq, integrality,
    perfis, P_dsl_nom, bsfc_efetivo_g_kWh."""
    perfis = construir_perfis_representativos(cen, bonus_PR_fv=bonus_PR_fv)
    N = _n_total_vars()
    S = len(CENARIOS_CLIMATICOS)
    T = HORAS_DIA

    # ---- Fatores de perdas eletricas por caminho ----
    if usar_perdas_no_milp:
        eta_fv_direct  = _eta('solar_direct',     usar_perdas_transformador)
        eta_fv_bat     = _eta('solar_to_battery', usar_perdas_transformador)
        eta_hid_direct = _eta('hydro_direct',     usar_perdas_transformador)
        eta_hid_bat    = _eta('hydro_to_battery', usar_perdas_transformador)
        eta_eol_direct = _eta('wind_direct',      usar_perdas_transformador)
        eta_eol_bat    = _eta('wind_to_battery',  usar_perdas_transformador)
        eta_dsl_direct = _eta('motor_direct',     usar_perdas_transformador)
        eta_dsl_bat    = _eta('motor_to_battery', usar_perdas_transformador)
        eta_bat_load   = _eta('battery_to_load',  usar_perdas_transformador)
    else:
        eta_fv_direct = eta_fv_bat = 1.0
        eta_hid_direct = eta_hid_bat = 1.0
        eta_eol_direct = eta_eol_bat = 1.0
        eta_dsl_direct = eta_dsl_bat = 1.0
        eta_bat_load = 1.0

    # ---- CRFs e coeficientes anualizados ----
    CRF_fv = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(25, horizonte_anos))
    CRF_eol = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    CRF_bat = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(12, horizonte_anos))
    CRF_hid = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    CRF_dsl = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(15, horizonte_anos))

    A_fv = (CRF_fv + p_eco.om_fv_pct) * p_eco.capex_fv_R_Wp_efetivo * 1000.0
    A_bat = (CRF_bat + p_eco.om_bateria_pct) * p_eco.capex_bateria_R_kWh_efetivo
    A_eol = (CRF_eol + p_eco.om_eolica_pct) * p_eco.capex_eolica_R_kW_efetivo
    A_hid = (CRF_hid + p_eco.om_hidro_pct) * p_eco.capex_hidro_R_kW_efetivo
    # Diesel anualizado: CAPEX*CRF + OM_pct (standby fixo, mesmo sem uso)
    A_dsl = (CRF_dsl + p_eco.om_diesel_pct) * p_eco.capex_diesel_R_kW_efetivo

    # Custo variavel do diesel por kWh entregue
    # BSFC: linearidade do MILP impede curva U direta. Duas opcoes:
    #  - usar_bsfc_curva_U=False (default): BSFC plena carga (otimista).
    #  - usar_bsfc_curva_U=True : BSFC penalizado em carga parcial (conservador).
    # Penalidade fenomenologica (mesma formula de ModeloGeradorDiesel.bsfc_carga_parcial):
    #   penalidade(load_frac) = 1 + 0.6 * (1 - load_frac)^2
    # Em load_frac=0.30 (LOAD_FRAC_DIESEL_MIN): penalidade=1.294 (+29,4%).
    # Em load_frac=0.50: penalidade=1.15 (+15%).
    densidade_diesel = 0.85
    if usar_bsfc_curva_U:
        lf = float(np.clip(bsfc_load_frac_avaliacao, LOAD_FRAC_DIESEL_MIN, 1.0))
        penalidade_bsfc = 1.0 + 0.6 * (1.0 - lf) ** 2
    else:
        penalidade_bsfc = 1.0
    bsfc_efetivo_g_kWh = bsfc_g_kWh * penalidade_bsfc
    consumo_L_por_kWh = bsfc_efetivo_g_kWh / 1000.0 / densidade_diesel
    custo_combustivel = consumo_L_por_kWh * p_eco.preco_diesel_R_L
    custo_co2 = (co2_g_kWh / 1e6) * p_eco.custo_CO2_R_ton
    c_dsl_kWh = custo_combustivel + custo_co2

    # Diesel: capacidade fixa
    pico_kW = max(perfis.carga[s].max() for s in CENARIOS_CLIMATICOS)
    P_dsl_nom = DIESEL_OVERSIZE_FACTOR * pico_kW
    P_dsl_min = LOAD_FRAC_DIESEL_MIN * P_dsl_nom

    # ---- Vetor de custos ----
    c = np.zeros(N)
    c[IDX_X_FV] = A_fv
    c[IDX_X_BAT] = A_bat
    c[IDX_X_EOL] = A_eol
    c[IDX_X_HID] = A_hid
    c[IDX_X_DSL] = A_dsl  # standby + CAPEX anualizado (mesmo sem uso)

    for s_idx, s in enumerate(CENARIOS_CLIMATICOS):
        prob = PROB_CENARIO_CLIMATICO[s]
        peso = prob * DIAS_POR_ANO
        for t in range(T):
            c[_idx_hourly(s_idx, t, 'P_dsl')] += peso * c_dsl_kWh
            c[_idx_hourly(s_idx, t, 'u_dsl')] += peso * CUSTO_MANUTENCAO_DSL_R_H
            c[_idx_hourly(s_idx, t, 'start_dsl')] += peso * CUSTO_PARTIDA_DIESEL_R
            c[_idx_hourly(s_idx, t, 'ENS')] += peso * ENS_PENALTY_R_KWH
            c[_idx_hourly(s_idx, t, 'P_dsl_bat')] += peso * EPSILON_FLOW

    # MODO PRINCIPAL: minimizar combustivel -> CAPEX vira desempate (epsilon pequeno)
    if minimizar_combustivel:
        c[IDX_X_FV]  *= epsilon_capex_objetivo
        c[IDX_X_BAT] *= epsilon_capex_objetivo
        c[IDX_X_EOL] *= epsilon_capex_objetivo
        c[IDX_X_HID] *= epsilon_capex_objetivo
        c[IDX_X_DSL] *= epsilon_capex_objetivo

    # ---- Restricoes ----
    A_ub_rows: List[np.ndarray] = []
    b_ub_vals: List[float] = []
    A_eq_rows: List[np.ndarray] = []
    b_eq_vals: List[float] = []
    BIG_M = 1e6

    for s_idx, s in enumerate(CENARIOS_CLIMATICOS):
        for t in range(T):
            def i(v):
                return _idx_hourly(s_idx, t, v)

            # R1. Balanco energetico da CARGA com perdas eletricas (igualdade)
            # eta*P_dsl_load + eta*P_fv_load + eta*P_eol_load + eta*P_hid_load
            #     + eta_bat_load*P_bat_load + ENS = load
            #
            # Energia LIQUIDA entregue a carga = energia bruta apos perdas
            # externas por caminho (cabos AC, conexoes, transformador opcional).
            # NAO reaplica SOLAR_PR, ETA_CH ou ETA_DIS (ja contabilizados em
            # outros pontos). Em paralelo, D1-D7 garantem coerencia entre
            # P_dsl, P_dsl_load, P_dsl_bat e P_dsl_dump (decomposicao da fonte).
            row = np.zeros(N)
            row[i('P_dsl_load')] = eta_dsl_direct
            row[i('P_fv_load')]  = eta_fv_direct
            row[i('P_eol_load')] = eta_eol_direct
            row[i('P_hid_load')] = eta_hid_direct
            row[i('P_bat_load')] = eta_bat_load
            row[i('ENS')] = 1.0
            A_eq_rows.append(row); b_eq_vals.append(perfis.carga[s][t])

            # R2. P_fv <= x_fv * yield_fv
            row = np.zeros(N)
            row[i('P_fv')] = 1.0
            row[IDX_X_FV] = -perfis.yield_fv[s][t]
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R3. P_eol <= x_eol * yield_eol
            row = np.zeros(N)
            row[i('P_eol')] = 1.0
            row[IDX_X_EOL] = -perfis.yield_eol[s][t]
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R4. P_hid <= x_hid * yield_hid
            row = np.zeros(N)
            row[i('P_hid')] = 1.0
            row[IDX_X_HID] = -perfis.yield_hid[s][t]
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R5. P_dsl <= P_dsl_nom * u_dsl
            row = np.zeros(N)
            row[i('P_dsl')] = 1.0
            row[i('u_dsl')] = -P_dsl_nom
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # P_dsl >= P_dsl_min * u_dsl
            row = np.zeros(N)
            row[i('P_dsl')] = -1.0
            row[i('u_dsl')] = P_dsl_min
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R6. Partida diesel
            # start_dsl[t,s] >= u_dsl[t,s] - u_dsl[t-1,s]
            # Em t=0 o estado inicial do motor (t=-1) depende do modo:
            #  - motor_sempre_ligado=True : motor ON em t=-1 -> RHS=1
            #    (start_dsl[0]>=u_dsl[0]-1; com u_dsl[0]=1, sem partida obrigatoria)
            #  - motor_sempre_ligado=False: motor OFF em t=-1 -> RHS=0
            #    (start_dsl[0]>=u_dsl[0]; partida e contabilizada se u_dsl[0]=1)
            row = np.zeros(N)
            row[i('start_dsl')] = -1.0
            row[i('u_dsl')] = 1.0
            if t > 0:
                row[_idx_hourly(s_idx, t - 1, 'u_dsl')] = -1.0
                A_ub_rows.append(row); b_ub_vals.append(0.0)
            else:
                # t=0: RHS depende do estado inicial assumido
                rhs_t0 = 1.0 if motor_sempre_ligado else 0.0
                A_ub_rows.append(row); b_ub_vals.append(rhs_t0)

            # R7. P_ch <= C_rate_ch * x_bat
            row = np.zeros(N)
            row[i('P_ch')] = 1.0
            row[IDX_X_BAT] = -C_RATE_CH
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R8. P_dis <= C_rate_dis * x_bat
            row = np.zeros(N)
            row[i('P_dis')] = 1.0
            row[IDX_X_BAT] = -C_RATE_DIS
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R9. Exclusao carga/descarga
            row = np.zeros(N)
            row[i('P_ch')] = 1.0
            row[i('z_ch')] = -BIG_M
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            row = np.zeros(N)
            row[i('P_dis')] = 1.0
            row[i('z_dis')] = -BIG_M
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            row = np.zeros(N)
            row[i('z_ch')] = 1.0
            row[i('z_dis')] = 1.0
            A_ub_rows.append(row); b_ub_vals.append(1.0)

            # R10. Dinamica SOC
            row = np.zeros(N)
            row[i('E_bat')] = 1.0
            row[i('P_ch')] = -ETA_CH * DT_HORA
            row[i('P_dis')] = DT_HORA / ETA_DIS
            if t == 0:
                row[IDX_X_BAT] = -SOC_INIT_FRAC
            else:
                row[_idx_hourly(s_idx, t - 1, 'E_bat')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            # R11. Limites SOC
            row = np.zeros(N)
            row[i('E_bat')] = -1.0
            row[IDX_X_BAT] = SOC_MIN_FRAC
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            row = np.zeros(N)
            row[i('E_bat')] = 1.0
            row[IDX_X_BAT] = -SOC_MAX_FRAC
            A_ub_rows.append(row); b_ub_vals.append(0.0)

            # R13. Decomposicao de fluxos
            # D1: P_dsl = P_dsl_load + P_dsl_bat + P_dsl_dump
            # P_dsl_dump absorve excesso quando motor sempre ligado produz
            # acima da carga + capacidade de carregamento da bateria.
            row = np.zeros(N)
            row[i('P_dsl')] = 1.0
            row[i('P_dsl_load')] = -1.0
            row[i('P_dsl_bat')] = -1.0
            row[i('P_dsl_dump')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            row = np.zeros(N)
            row[i('P_fv')] = 1.0
            row[i('P_fv_load')] = -1.0
            row[i('P_fv_bat')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            row = np.zeros(N)
            row[i('P_eol')] = 1.0
            row[i('P_eol_load')] = -1.0
            row[i('P_eol_bat')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            row = np.zeros(N)
            row[i('P_hid')] = 1.0
            row[i('P_hid_load')] = -1.0
            row[i('P_hid_bat')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            # D5: P_ch = eta*P_dsl_bat + eta*P_fv_bat + eta*P_eol_bat + eta*P_hid_bat
            # P_ch representa potencia LIQUIDA chegando ao ponto de carga da
            # bateria, apos perdas externas de caminho (cabos AC). Em seguida,
            # o SOC (R10) aplica ETA_CH como eficiencia INTERNA de carga.
            row = np.zeros(N)
            row[i('P_ch')] = 1.0
            row[i('P_dsl_bat')] = -eta_dsl_bat
            row[i('P_fv_bat')]  = -eta_fv_bat
            row[i('P_eol_bat')] = -eta_eol_bat
            row[i('P_hid_bat')] = -eta_hid_bat
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            row = np.zeros(N)
            row[i('P_dis')] = 1.0
            row[i('P_bat_load')] = -1.0
            A_eq_rows.append(row); b_eq_vals.append(0.0)

            # Proibir diesel carregar bateria, se solicitado
            if not permitir_diesel_carregar_bateria:
                row = np.zeros(N)
                row[i('P_dsl_bat')] = 1.0
                A_eq_rows.append(row); b_eq_vals.append(0.0)

        # R12. Ciclicidade do SOC: E_bat[T-1] = SOC_init * x_bat
        row = np.zeros(N)
        row[_idx_hourly(s_idx, T - 1, 'E_bat')] = 1.0
        row[IDX_X_BAT] = -SOC_INIT_FRAC
        A_eq_rows.append(row); b_eq_vals.append(0.0)

    # R9 opcional: backup mandatorio do diesel
    if use_r9_backup and alpha_r9 > 0.0:
        row = np.zeros(N)
        for s_idx, s in enumerate(CENARIOS_CLIMATICOS):
            prob = PROB_CENARIO_CLIMATICO[s]
            for t in range(T):
                row[_idx_hourly(s_idx, t, 'P_dsl')] = -prob * DIAS_POR_ANO
        A_ub_rows.append(row)
        b_ub_vals.append(-alpha_r9 * perfis.demanda_total_esperada_kWh)

    # Restricao opcional de ENS maximo
    if usar_restricao_ens_max and ens_max_frac > 0.0:
        row = np.zeros(N)
        for s_idx, s in enumerate(CENARIOS_CLIMATICOS):
            prob = PROB_CENARIO_CLIMATICO[s]
            for t in range(T):
                row[_idx_hourly(s_idx, t, 'ENS')] = prob * DIAS_POR_ANO
        A_ub_rows.append(row)
        b_ub_vals.append(ens_max_frac * perfis.demanda_total_esperada_kWh)

    # ============================================================
    # RESTRICAO R8b: USO MINIMO OBRIGATORIO DO DIESEL (modo principal)
    # ============================================================
    # diesel_liquido_esperado >= diesel_min_frac_demanda * demanda_total_esperada
    # Usa P_dsl_load (energia direta) ponderada por prob e eta_dsl_direct.
    #
    # APROXIMACAO conhecida: o RHS usa demanda_total_esperada (bruta), nao
    # demanda atendida liquida (demanda - ENS). Em principio, com ENS > 0 a
    # restricao "afrouxa" para a demanda atendida real. Na pratica:
    #  - ENS_PENALTY=100k R$/kWh garante ENS ~ 0 nos cenarios representativos.
    #  - O gap entre demanda bruta e atendida e <0,1% em casos viaveis.
    #  - Linearizar a restricao com ENS como variavel introduz um termo
    #    complicado (E_dsl >= alpha*(D-ENS) -> E_dsl + alpha*ENS >= alpha*D),
    #    que e LINEAR mas mistura recursos diferentes na mesma constraint.
    # Decisao: manter forma simples; a aproximacao e benigna porque
    # forca um pouco MAIS diesel do que estritamente necessario (conservador).
    if motor_obrigatorio and diesel_min_frac_demanda > 0.0:
        demanda_anual_esp = perfis.demanda_total_esperada_kWh
        row = np.zeros(N)
        for s_idx_r, s_r in enumerate(CENARIOS_CLIMATICOS):
            prob_r = PROB_CENARIO_CLIMATICO[s_r]
            peso_r = prob_r * DIAS_POR_ANO
            for t_r in range(T):
                row[_idx_hourly(s_idx_r, t_r, 'P_dsl_load')] = -peso_r * eta_dsl_direct
                if permitir_diesel_carregar_bateria:
                    # diesel via bateria: eta_dsl_bat (entrada da bat) * eta_bat_load (saida)
                    row[_idx_hourly(s_idx_r, t_r, 'P_dsl_bat')] += -peso_r * eta_dsl_bat * eta_bat_load
        A_ub_rows.append(row)
        b_ub_vals.append(-diesel_min_frac_demanda * demanda_anual_esp)

    # ============================================================
    # RESTRICAO OPCIONAL: HORAS MINIMAS DE OPERACAO DO MOTOR (ano)
    # ============================================================
    if diesel_min_horas_ano is not None and diesel_min_horas_ano > 0:
        row = np.zeros(N)
        for s_idx_h, s_h in enumerate(CENARIOS_CLIMATICOS):
            prob_h = PROB_CENARIO_CLIMATICO[s_h]
            peso_h = prob_h * DIAS_POR_ANO * DT_HORA
            for t_h in range(T):
                row[_idx_hourly(s_idx_h, t_h, 'u_dsl')] = -peso_h
        A_ub_rows.append(row)
        b_ub_vals.append(-float(diesel_min_horas_ano))

    # ============================================================
    # RESTRICAO OPCIONAL: CAPEX MAXIMO (orcamento)
    # ============================================================
    if capex_max_R is not None and capex_max_R > 0:
        row = np.zeros(N)
        row[IDX_X_FV]  = p_eco.capex_fv_R_Wp_efetivo * 1000.0
        row[IDX_X_BAT] = p_eco.capex_bateria_R_kWh_efetivo
        row[IDX_X_EOL] = p_eco.capex_eolica_R_kW_efetivo
        row[IDX_X_HID] = p_eco.capex_hidro_R_kW_efetivo
        row[IDX_X_DSL] = p_eco.capex_diesel_R_kW_efetivo
        A_ub_rows.append(row)
        b_ub_vals.append(float(capex_max_R))

    # MOTOR SEMPRE LIGADO: forca u_dsl[t,s] = 1 (filosofia "motor central")
    if motor_sempre_ligado:
        for s_idx_force in range(S):
            for t_force in range(T):
                row = np.zeros(N)
                row[_idx_hourly(s_idx_force, t_force, 'u_dsl')] = 1.0
                A_eq_rows.append(row); b_eq_vals.append(1.0)
                row = np.zeros(N)
                row[_idx_hourly(s_idx_force, t_force, 'start_dsl')] = 1.0
                A_eq_rows.append(row); b_eq_vals.append(0.0)

    # Integralidade
    integrality = np.zeros(N, dtype=int)
    for s_idx in range(S):
        for t in range(T):
            for b_local in BINARY_LOCAL_IDX:
                idx = N_CAP + s_idx * T * N_VARS_PER_HOUR + t * N_VARS_PER_HOUR + b_local
                integrality[idx] = 1

    A_ub = np.array(A_ub_rows) if A_ub_rows else np.zeros((0, N))
    b_ub = np.array(b_ub_vals) if b_ub_vals else np.zeros(0)
    A_eq = np.array(A_eq_rows) if A_eq_rows else np.zeros((0, N))
    b_eq = np.array(b_eq_vals) if b_eq_vals else np.zeros(0)

    return c, A_ub, b_ub, A_eq, b_eq, integrality, perfis, P_dsl_nom, bsfc_efetivo_g_kWh


# ============================================================================
# 6. FUNCAO PRINCIPAL DE OTIMIZACAO
# ============================================================================

def otimizar_integrado(
    cen: Cenario,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = BSFC_PADRAO_G_KWH,
    co2_g_kWh: float = 742.3,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    permitir_eolica: bool = True,
    permitir_fv: bool = True,
    permitir_bateria: bool = True,
    permitir_hidrocinetica: bool = True,
    permitir_diesel: bool = True,
    use_r9_backup: bool = False,
    alpha_r9: float = 0.0,
    usar_restricao_ens_max: bool = False,
    ens_max_frac: float = 0.001,
    permitir_diesel_carregar_bateria: bool = False,
    motor_sempre_ligado: bool = False,
    usar_perdas_no_milp: bool = True,
    usar_perdas_transformador: bool = False,
    motor_obrigatorio: bool = True,
    minimizar_combustivel: bool = True,
    diesel_min_frac_demanda: float = 0.125,
    diesel_min_horas_ano: Optional[float] = None,
    epsilon_capex_objetivo: float = 1e-4,
    capex_max_R: Optional[float] = None,
    usar_bsfc_curva_U: bool = False,
    bsfc_load_frac_avaliacao: float = LOAD_FRAC_DIESEL_MIN,
    time_limit: float = 300.0,
    verbose: bool = False,
) -> ResultadoIntegrado:
    """Otimiza o microgrid via MILP integrado.

    Parameters
    ----------
    cen : Cenario
        Cenario de DEMANDA (A/B/C). Nao confunda com cenarios climaticos.
    p_eco : ParametrosExergoEconomicos
        Use modo_rio_negro() para flutuantes amazonicos.
    horizonte_anos : int, default 15
        Horizonte para CRFs (anuidades).
    bsfc_g_kWh : float
        BSFC plena carga (vem do simulador 0D).
    co2_g_kWh : float
        Emissoes de CO2 por kWh diesel (g/kWh).
    bonus_PR_fv : float
        Multiplicador PR do FV (1.07 em Rio Negro).
    permitir_eolica : bool
        Se False, x_eol fixo em 0.
    use_r9_backup : bool, default False
        Se True, motor cobre alpha_r9 da demanda anual. Default: OFF
        (confiabilidade vem dos cenarios + ENS_PENALTY).
    alpha_r9 : float, default 0.0
        Fracao minima da demanda anual coberta pelo motor (se use_r9_backup).
    usar_restricao_ens_max : bool, default False
        Se True, ENS_esperado <= ens_max_frac * demanda_esperada.
    ens_max_frac : float, default 0.001
        Fracao maxima de ENS sobre a demanda esperada (se usar_restricao_ens_max).
    permitir_diesel_carregar_bateria : bool, default False
        Se False, P_dsl_bat = 0 (motor nao carrega bateria).
    motor_sempre_ligado : bool, default False
        Modo SENSIBILIDADE: forca u_dsl=1 em todas as horas (motor 24h ON).
        Modo PRINCIPAL (False): u_dsl e variavel de decisao, solver escolhe
        quando ligar.
    usar_perdas_no_milp : bool, default True
        Se True, aplica eta_caminho (FV->load, FV->bat, etc.) dentro do MILP.
    usar_perdas_transformador : bool, default False
        Se True, adiciona LOSS_FACTORS['transformer'] aos caminhos diretos.
    motor_obrigatorio : bool, default True
        Se True, x_dsl >= P_dsl_nom (motor obrigatoriamente instalado).
        Necessario para diesel_min_frac_demanda > 0.
    minimizar_combustivel : bool, default True
        Modo PRINCIPAL: objetivo principal e minimizar litros de combustivel;
        CAPEX entra como desempate via epsilon_capex_objetivo.
        Se False, minimiza custo total (combustivel + CAPEX anualizado).
    diesel_min_frac_demanda : float, default 0.125
        Restricao R8b: diesel cobre pelo menos esta fracao da demanda anual
        esperada. Default 12.5% (calibrado pelo gap LP-horario vs MILP sazonal).
    diesel_min_horas_ano : float, optional
        Restricao opcional: motor deve operar pelo menos N horas/ano (em
        valor esperado ponderado por probabilidades dos cenarios).
    epsilon_capex_objetivo : float, default 1e-4
        Peso do CAPEX no objetivo quando minimizar_combustivel=True. Valor
        pequeno garante que CAPEX so desempata, nao domina.
    capex_max_R : float, optional
        Restricao opcional de orcamento maximo total de CAPEX (R$).
    usar_bsfc_curva_U : bool, default False
        Se True, aplica penalidade fenomenologica em BSFC para refletir
        operacao em carga parcial (linearizacao da curva U do diesel).
        Penalidade = 1 + 0.6*(1-load_frac)^2. Em load_frac=0.30: +29.4%.
        Mais conservador para estimativas; default False mantem retrocompat.
    bsfc_load_frac_avaliacao : float, default LOAD_FRAC_DIESEL_MIN (0.30)
        Fracao de carga usada na curva U quando usar_bsfc_curva_U=True.
        Saturado em [LOAD_FRAC_DIESEL_MIN, 1.0].
    time_limit : float, default 300.0
        Tempo limite do solver (segundos).
    verbose : bool, default False
        Imprime progresso.

    Returns
    -------
    ResultadoIntegrado com capacidades otimas, despacho por cenario,
    participacao de fontes, metricas esperadas.
    """
    # Validacao de combinacoes inconsistentes (item 13)
    if motor_sempre_ligado and not motor_obrigatorio:
        warnings.warn(
            "motor_sempre_ligado=True implica motor obrigatorio. "
            "Setando motor_obrigatorio=True automaticamente.",
            stacklevel=2,
        )
        motor_obrigatorio = True
    if minimizar_combustivel and not motor_obrigatorio:
        # Minimizar combustivel sem motor obrigatorio resulta em diesel = 0
        # (trivial). Provavelmente nao e o que o usuario quer.
        warnings.warn(
            "minimizar_combustivel=True com motor_obrigatorio=False resulta "
            "em diesel zero (otimizacao trivial). Considere motor_obrigatorio=True.",
            stacklevel=2,
        )

    if verbose:
        print(f"[Integrado] Construindo MILP para cenario de demanda {cen.codigo}...")

    c, A_ub, b_ub, A_eq, b_eq, integrality, perfis, P_dsl_nom, bsfc_efetivo_g_kWh = \
        _construir_milp_integrado(
            cen, p_eco, horizonte_anos, bsfc_g_kWh, co2_g_kWh, bonus_PR_fv,
            permitir_eolica, use_r9_backup, alpha_r9,
            usar_restricao_ens_max, ens_max_frac,
            permitir_diesel_carregar_bateria,
            motor_sempre_ligado=motor_sempre_ligado,
            usar_perdas_no_milp=usar_perdas_no_milp,
            usar_perdas_transformador=usar_perdas_transformador,
            motor_obrigatorio=motor_obrigatorio,
            minimizar_combustivel=minimizar_combustivel,
            diesel_min_frac_demanda=diesel_min_frac_demanda,
            diesel_min_horas_ano=diesel_min_horas_ano,
            epsilon_capex_objetivo=epsilon_capex_objetivo,
            capex_max_R=capex_max_R,
            usar_bsfc_curva_U=usar_bsfc_curva_U,
            bsfc_load_frac_avaliacao=bsfc_load_frac_avaliacao,
        )
    N = len(c)
    S = len(CENARIOS_CLIMATICOS)
    T = HORAS_DIA

    # Bounds
    lb = np.zeros(N)
    ub = np.full(N, np.inf)

    ub[IDX_X_FV] = cen.pot_fv_max_kWp if permitir_fv else 0.0
    ub[IDX_X_BAT] = (max(20.0, perfis.demanda_total_esperada_kWh / 365.0 * 2)
                    if permitir_bateria else 0.0)
    ub[IDX_X_EOL] = 5.0 if permitir_eolica else 0.0
    ub[IDX_X_HID] = (max(perfis.carga[CENARIOS_CLIMATICOS[0]].max() * 1.5, 5.0)
                    if permitir_hidrocinetica else 0.0)
    if permitir_diesel:
        lb[IDX_X_DSL] = P_dsl_nom
        ub[IDX_X_DSL] = P_dsl_nom
    else:
        lb[IDX_X_DSL] = 0.0
        ub[IDX_X_DSL] = 0.0

    for s_idx in range(S):
        for t in range(T):
            for b_local in BINARY_LOCAL_IDX:
                var_name = VAR_LABELS[b_local]
                idx = _idx_hourly(s_idx, t, var_name)
                ub[idx] = 1.0
            # Se diesel proibido, zera todas as variaveis horarias do motor
            if not permitir_diesel:
                for var_name in ('P_dsl', 'u_dsl', 'start_dsl',
                                 'P_dsl_load', 'P_dsl_bat', 'P_dsl_dump'):
                    idx = _idx_hourly(s_idx, t, var_name)
                    ub[idx] = 0.0

    if verbose:
        print(f"[Integrado] {N} vars, {A_ub.shape[0]} ineq, {A_eq.shape[0]} eq, "
              f"{int(integrality.sum())} binarias")

    constraints = []
    if A_ub.shape[0] > 0:
        constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))
    if A_eq.shape[0] > 0:
        constraints.append(LinearConstraint(A_eq, b_eq, b_eq))

    res = milp(
        c=c,
        constraints=constraints,
        bounds=Bounds(lb, ub),
        integrality=integrality,
        options={'time_limit': time_limit, 'disp': verbose, 'mip_rel_gap': 0.005},
    )

    if not res.success:
        msg = getattr(res, "message", "MILP failed")
        warnings.warn(f"MILP integrado falhou: {msg}")
        return ResultadoIntegrado(status=f"FAIL: {msg}", cenario_demanda=cen.codigo)

    return _extrair_resultado(
        res.x, res.fun, cen, p_eco, perfis, P_dsl_nom, horizonte_anos,
        bsfc_efetivo_g_kWh, co2_g_kWh,
        permitir_eolica=permitir_eolica,
        use_r9_backup=use_r9_backup, alpha_r9=alpha_r9,
        usar_restricao_ens_max=usar_restricao_ens_max, ens_max_frac=ens_max_frac,
        permitir_diesel_carregar_bateria=permitir_diesel_carregar_bateria,
        motor_sempre_ligado=motor_sempre_ligado,
        usar_perdas_no_milp=usar_perdas_no_milp,
        usar_perdas_transformador=usar_perdas_transformador,
        motor_obrigatorio=motor_obrigatorio,
        minimizar_combustivel=minimizar_combustivel,
        diesel_min_frac_demanda=diesel_min_frac_demanda,
        diesel_min_horas_ano=diesel_min_horas_ano,
        epsilon_capex_objetivo=epsilon_capex_objetivo,
        capex_max_R=capex_max_R,
    )


# ============================================================================
# 7. EXTRACAO E POS-PROCESSAMENTO
# ============================================================================

def _extrair_resultado(
    x: np.ndarray, obj_val: float, cen: Cenario,
    p_eco: ParametrosExergoEconomicos, perfis: PerfisRepresentativos,
    P_dsl_nom: float, horizonte_anos: int,
    bsfc_g_kWh: float, co2_g_kWh: float,
    permitir_eolica: bool,
    use_r9_backup: bool, alpha_r9: float,
    usar_restricao_ens_max: bool, ens_max_frac: float,
    permitir_diesel_carregar_bateria: bool,
    motor_sempre_ligado: bool = False,
    usar_perdas_no_milp: bool = True,
    usar_perdas_transformador: bool = False,
    motor_obrigatorio: bool = True,
    minimizar_combustivel: bool = True,
    diesel_min_frac_demanda: float = 0.125,
    diesel_min_horas_ano: Optional[float] = None,
    epsilon_capex_objetivo: float = 1e-4,
    capex_max_R: Optional[float] = None,
) -> ResultadoIntegrado:
    """Extrai dataclass ResultadoIntegrado a partir do vetor x da MILP."""
    T = HORAS_DIA
    dias = DIAS_POR_ANO

    # Capacidades
    x_fv = float(x[IDX_X_FV])
    x_bat = float(x[IDX_X_BAT])
    x_eol = float(x[IDX_X_EOL])
    x_hid = float(x[IDX_X_HID])
    x_dsl = float(x[IDX_X_DSL])

    # CAPEX
    capex_fv = x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
    capex_bat = x_bat * p_eco.capex_bateria_R_kWh_efetivo
    capex_eol = x_eol * p_eco.capex_eolica_R_kW_efetivo
    capex_hid = x_hid * p_eco.capex_hidro_R_kW_efetivo
    capex_dsl = x_dsl * p_eco.capex_diesel_R_kW_efetivo
    capex_tot = capex_fv + capex_bat + capex_eol + capex_hid + capex_dsl

    # Anuidades
    CRF_fv = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(25, horizonte_anos))
    CRF_eol = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    CRF_bat = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(12, horizonte_anos))
    CRF_hid = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(20, horizonte_anos))
    CRF_dsl = fator_recuperacao_capital(p_eco.taxa_desconto_real, min(15, horizonte_anos))
    capex_anual = (
        (CRF_fv + p_eco.om_fv_pct) * capex_fv
        + (CRF_bat + p_eco.om_bateria_pct) * capex_bat
        + (CRF_eol + p_eco.om_eolica_pct) * capex_eol
        + (CRF_hid + p_eco.om_hidro_pct) * capex_hid
        + (CRF_dsl + p_eco.om_diesel_pct) * capex_dsl
    )
    capex_dsl_anual = (CRF_dsl + p_eco.om_diesel_pct) * capex_dsl
    custo_standby = p_eco.om_diesel_pct * capex_dsl  # standby (somente OM)

    # ---- Coleta perfis de despacho por cenario ----
    rows = []
    E_fv_total = E_eol_total = E_hid_total = E_bat_total = E_dsl_total = 0.0
    ENS_total = 0.0
    P_dump_total = 0.0  # excesso anual descartado (kWh)
    horas_dsl = 0.0
    partidas_dsl = 0.0
    soc_min_obs = 1.0
    soc_max_obs = 0.0
    demanda_total = 0.0

    # Acumuladores para participacao por fonte (anuais esperados, ponderados pela prob)
    p_solar_dir = p_hid_dir = p_eol_dir = p_dsl_dir = 0.0
    p_solar_bat = p_hid_bat = p_eol_bat = p_dsl_bat = 0.0

    # Acumuladores POR CENARIO CLIMATICO (sem ponderar por prob - cada cenario "puro")
    # Usado para gerar tabela_participacao_fontes_por_cenario_climatico.
    acum_por_s = {s: {
        'solar_dir': 0.0, 'hid_dir': 0.0, 'eol_dir': 0.0, 'dsl_dir': 0.0,
        'solar_bat': 0.0, 'hid_bat': 0.0, 'eol_bat': 0.0, 'dsl_bat': 0.0,
        'descarga_bat': 0.0, 'demanda': 0.0, 'ens': 0.0,
    } for s in CENARIOS_CLIMATICOS}

    for s_idx, s in enumerate(CENARIOS_CLIMATICOS):
        prob = PROB_CENARIO_CLIMATICO[s]
        peso_anual = prob * dias

        for t in range(T):
            def gv(v):
                return float(x[_idx_hourly(s_idx, t, v)])

            row = {
                'cenario_climatico': s,
                'label_cenario': LABEL_CENARIO_CLIMATICO[s],
                'prob': prob, 'hora': t,
                'load_kW': perfis.carga[s][t],
                'P_dsl_kW': gv('P_dsl'),
                'u_dsl': int(round(gv('u_dsl'))),
                'start_dsl': int(round(gv('start_dsl'))),
                'P_fv_kW': gv('P_fv'),
                'P_eol_kW': gv('P_eol'),
                'P_hid_kW': gv('P_hid'),
                'P_ch_kW': gv('P_ch'),
                'P_dis_kW': gv('P_dis'),
                'E_bat_kWh': gv('E_bat'),
                'ENS_kW': gv('ENS'),
                'P_dsl_dump_kW': gv('P_dsl_dump'),
                'P_dsl_load': gv('P_dsl_load'),
                'P_dsl_bat': gv('P_dsl_bat'),
                'P_fv_load': gv('P_fv_load'),
                'P_fv_bat': gv('P_fv_bat'),
                'P_eol_load': gv('P_eol_load'),
                'P_eol_bat': gv('P_eol_bat'),
                'P_hid_load': gv('P_hid_load'),
                'P_hid_bat': gv('P_hid_bat'),
                'P_bat_load': gv('P_bat_load'),
            }
            row['SOC_frac'] = row['E_bat_kWh'] / x_bat if x_bat > 1e-6 else 0.0
            rows.append(row)

            E_fv_total += peso_anual * row['P_fv_kW']
            E_eol_total += peso_anual * row['P_eol_kW']
            E_hid_total += peso_anual * row['P_hid_kW']
            E_bat_total += peso_anual * row['P_dis_kW']
            E_dsl_total += peso_anual * row['P_dsl_kW']
            ENS_total += peso_anual * row['ENS_kW']
            P_dump_total += peso_anual * row['P_dsl_dump_kW']
            horas_dsl += peso_anual * row['u_dsl']
            partidas_dsl += peso_anual * row['start_dsl']
            demanda_total += peso_anual * row['load_kW']

            p_solar_dir += peso_anual * row['P_fv_load']
            p_hid_dir += peso_anual * row['P_hid_load']
            p_eol_dir += peso_anual * row['P_eol_load']
            p_dsl_dir += peso_anual * row['P_dsl_load']
            p_solar_bat += peso_anual * row['P_fv_bat']
            p_hid_bat += peso_anual * row['P_hid_bat']
            p_eol_bat += peso_anual * row['P_eol_bat']
            p_dsl_bat += peso_anual * row['P_dsl_bat']

            # Acumular tambem por cenario climatico s (sem peso da probabilidade)
            # Multiplicador: dias por ano (cada hora representa 1h em 365 dias).
            a = acum_por_s[s]
            a['solar_dir'] += dias * row['P_fv_load']
            a['hid_dir']   += dias * row['P_hid_load']
            a['eol_dir']   += dias * row['P_eol_load']
            a['dsl_dir']   += dias * row['P_dsl_load']
            a['solar_bat'] += dias * row['P_fv_bat']
            a['hid_bat']   += dias * row['P_hid_bat']
            a['eol_bat']   += dias * row['P_eol_bat']
            a['dsl_bat']   += dias * row['P_dsl_bat']
            a['descarga_bat'] += dias * row['P_dis_kW']
            a['demanda']   += dias * row['load_kW']
            a['ens']       += dias * row['ENS_kW']

            if x_bat > 1e-6:
                soc_min_obs = min(soc_min_obs, row['SOC_frac'])
                soc_max_obs = max(soc_max_obs, row['SOC_frac'])

    df_disp = pd.DataFrame(rows)

    # ---- Participacao por cenario climatico (S1-S4) ----
    participacao_por_s = {}
    for s in CENARIOS_CLIMATICOS:
        a = acum_por_s[s]
        participacao_por_s[s] = _calcular_participacao_fontes(
            a['solar_dir'], a['hid_dir'], a['eol_dir'], a['dsl_dir'],
            a['solar_bat'], a['hid_bat'], a['eol_bat'], a['dsl_bat'],
            a['descarga_bat'], a['demanda'], a['ens'],
        )

    # ---- Pos-processamento: ParticipacaoFontes (agregado anual esperado) ----
    participacao = _calcular_participacao_fontes(
        p_solar_dir, p_hid_dir, p_eol_dir, p_dsl_dir,
        p_solar_bat, p_hid_bat, p_eol_bat, p_dsl_bat,
        E_bat_total, demanda_total, ENS_total,
    )

    # ---- OPEX e LCOE ----
    opex_esp = obj_val - capex_anual
    suprida = demanda_total - ENS_total
    lcoe = obj_val / suprida if suprida > 1e-6 else float('inf')
    atendimento = 100.0 * (1.0 - ENS_total / demanda_total) if demanda_total > 1e-6 else 0.0

    densidade = 0.85
    consumo_L = E_dsl_total * (bsfc_g_kWh / 1000.0 / densidade)

    # Diesel: instalado vs usado
    diesel_instalado = x_dsl > 1e-3
    diesel_usado = E_dsl_total > 1.0

    # Mix energetico (renovavel + diesel)
    E_renov = E_fv_total + E_eol_total + E_hid_total
    E_total_gerado = E_renov + E_dsl_total
    frac_renov = E_renov / E_total_gerado if E_total_gerado > 1e-6 else 0.0
    frac_diesel = E_dsl_total / E_total_gerado if E_total_gerado > 1e-6 else 0.0

    # ---- Perdas eletricas (bruta vs liquida por caminho) ----
    if usar_perdas_no_milp:
        eta_fv_d  = _eta('solar_direct',     usar_perdas_transformador)
        eta_fv_b  = _eta('solar_to_battery', usar_perdas_transformador)
        eta_hid_d = _eta('hydro_direct',     usar_perdas_transformador)
        eta_hid_b = _eta('hydro_to_battery', usar_perdas_transformador)
        eta_eol_d = _eta('wind_direct',      usar_perdas_transformador)
        eta_eol_b = _eta('wind_to_battery',  usar_perdas_transformador)
        eta_dsl_d = _eta('motor_direct',     usar_perdas_transformador)
        eta_dsl_b = _eta('motor_to_battery', usar_perdas_transformador)
    else:
        eta_fv_d = eta_fv_b = 1.0
        eta_hid_d = eta_hid_b = 1.0
        eta_eol_d = eta_eol_b = 1.0
        eta_dsl_d = eta_dsl_b = 1.0
    # Energia BRUTA total (gerada por todas as fontes)
    E_bruta_direta = p_solar_dir + p_hid_dir + p_eol_dir + p_dsl_dir
    E_bruta_bat = p_solar_bat + p_hid_bat + p_eol_bat + p_dsl_bat
    energia_bruta_total = E_bruta_direta + E_bruta_bat
    # Energia LIQUIDA total (apos perdas externas por caminho)
    E_liq_direta = (eta_fv_d * p_solar_dir + eta_hid_d * p_hid_dir
                    + eta_eol_d * p_eol_dir + eta_dsl_d * p_dsl_dir)
    E_liq_bat = (eta_fv_b * p_solar_bat + eta_hid_b * p_hid_bat
                 + eta_eol_b * p_eol_bat + eta_dsl_b * p_dsl_bat)
    energia_liquida_total = E_liq_direta + E_liq_bat
    perdas_total = energia_bruta_total - energia_liquida_total
    perdas_pct = (100.0 * perdas_total / demanda_total
                  if demanda_total > 1e-6 else 0.0)

    # ---- Diesel: util vs dump (modo principal minimizar_combustivel) ----
    # diesel_gerado_bruto = P_dsl_load + P_dsl_bat + P_dsl_dump
    # diesel_util_liquido = direto (eta) + via bateria (eta * eta_bat_load)
    # diesel_dump = excesso descartado por carga minima do motor
    diesel_gerado_bruto = E_dsl_total
    diesel_dump = P_dump_total
    # Diesel direto util (apos perdas)
    diesel_direto_liq = eta_dsl_d * p_dsl_dir
    # Diesel via bateria util: aproximacao baseada na fracao da carga da bat
    # vinda do diesel (eta_dsl_b * fracao da descarga atribuida ao diesel)
    carga_total_bat_anual = p_solar_bat + p_hid_bat + p_eol_bat + p_dsl_bat
    if carga_total_bat_anual > 1e-6:
        # Energia da bat atribuida ao diesel (proporcional)
        fracao_dsl_bat = (eta_dsl_b * p_dsl_bat) / max(
            eta_fv_b * p_solar_bat + eta_hid_b * p_hid_bat
            + eta_eol_b * p_eol_bat + eta_dsl_b * p_dsl_bat, 1e-9)
        diesel_via_bat_liq = fracao_dsl_bat * E_bat_total
    else:
        diesel_via_bat_liq = 0.0
    diesel_util_liq = diesel_direto_liq + diesel_via_bat_liq
    diesel_dump_pct = (100.0 * diesel_dump / diesel_gerado_bruto
                       if diesel_gerado_bruto > 1e-6 else 0.0)

    # Litros de diesel esperados (consumo sobre P_dsl_gerado total)
    # OBS: inclui dump - combustivel queima mesmo que energia seja descartada
    densidade_diesel_kg_L = 0.85
    litros_dsl_esp = (
        diesel_gerado_bruto * bsfc_g_kWh / 1000.0 / densidade_diesel_kg_L
    )

    # Baseline diesel puro: toda demanda atendida pelo diesel
    consumo_L_kWh_dsl = bsfc_g_kWh / 1000.0 / densidade_diesel_kg_L
    suprida_kWh = demanda_total - ENS_total
    litros_diesel_puro = consumo_L_kWh_dsl * suprida_kWh
    economia_L_ano = litros_diesel_puro - litros_dsl_esp
    economia_pct = (100.0 * economia_L_ano / litros_diesel_puro
                    if litros_diesel_puro > 1e-6 else 0.0)

    # Resumo por cenario
    resumo_cens = []
    for s in CENARIOS_CLIMATICOS:
        sub = df_disp[df_disp['cenario_climatico'] == s]
        resumo_cens.append({
            'cenario_climatico': s,
            'label': LABEL_CENARIO_CLIMATICO[s],
            'prob': PROB_CENARIO_CLIMATICO[s],
            'demanda_diaria_kWh': sub['load_kW'].sum(),
            'P_dsl_kWh': sub['P_dsl_kW'].sum(),
            'P_fv_kWh': sub['P_fv_kW'].sum(),
            'P_eol_kWh': sub['P_eol_kW'].sum(),
            'P_hid_kWh': sub['P_hid_kW'].sum(),
            'P_dis_kWh': sub['P_dis_kW'].sum(),
            'ENS_kWh': sub['ENS_kW'].sum(),
            'horas_motor_dia': int(sub['u_dsl'].sum()),
            'partidas_motor_dia': int(sub['start_dsl'].sum()),
            'SOC_min': sub['SOC_frac'].min() if x_bat > 1e-6 else 0.0,
            'SOC_max': sub['SOC_frac'].max() if x_bat > 1e-6 else 0.0,
        })
    df_resumo = pd.DataFrame(resumo_cens)

    # Config equivalente: USA diesel_instalado (nao diesel_usado)
    config_eq, config_eq_nome = _identificar_config_equivalente(
        tem_diesel=diesel_instalado, tem_fv=x_fv > 1e-3,
        tem_bateria=x_bat > 1e-3, tem_eolica=x_eol > 1e-3, tem_hidro=x_hid > 1e-3,
    )

    return ResultadoIntegrado(
        status='OK',
        custo_anual_total_R=float(obj_val),
        capex_anualizado_R=float(capex_anual),
        capex_diesel_anualizado_R=float(capex_dsl_anual),
        opex_esperado_R=float(opex_esp),
        penalidade_ens_esperada_R=float(ENS_total * ENS_PENALTY_R_KWH),
        kWp_FV=x_fv, kWh_BAT=x_bat, kW_EOL=x_eol, kW_HID=x_hid, kW_DSL=x_dsl,
        kW_BAT_pot=C_RATE_CH * x_bat,
        capex_fv_R=capex_fv, capex_bat_R=capex_bat, capex_eol_R=capex_eol,
        capex_hid_R=capex_hid, capex_dsl_R=capex_dsl, capex_total_R=capex_tot,
        diesel_instalado_bool=diesel_instalado,
        diesel_usado_bool=diesel_usado,
        backup_diesel_disponivel_bool=diesel_instalado,
        custo_standby_diesel_R_ano=float(custo_standby),
        LCOE_R_kWh=lcoe, ENS_kWh_esperado=ENS_total, atendimento_pct=atendimento,
        horas_diesel_esperadas=horas_dsl, partidas_diesel_esperadas=partidas_dsl,
        consumo_diesel_L_esperado=consumo_L, demanda_anual_kWh=demanda_total,
        E_fv_kWh=E_fv_total, E_eol_kWh=E_eol_total, E_hid_kWh=E_hid_total,
        E_bat_kWh=E_bat_total, E_dsl_kWh=E_dsl_total,
        P_dump_kWh_ano=P_dump_total,
        fracao_renovavel_energia=frac_renov,
        fracao_diesel_energia=frac_diesel,
        perdas_eletricas_total_kWh=perdas_total,
        perdas_eletricas_pct_demanda=perdas_pct,
        energia_bruta_total_kWh=energia_bruta_total,
        energia_liquida_total_kWh=energia_liquida_total,
        diesel_gerado_bruto_kWh=diesel_gerado_bruto,
        diesel_util_liquido_kWh=diesel_util_liq,
        diesel_dump_kWh=diesel_dump,
        diesel_dump_pct_diesel_gerado=diesel_dump_pct,
        litros_diesel_esperados=litros_dsl_esp,
        economia_combustivel_vs_diesel_puro_L_ano=economia_L_ano,
        economia_combustivel_pct=economia_pct,
        SOC_min_observado=soc_min_obs, SOC_max_observado=soc_max_obs,
        config_otima="OTIMO", config_equivalente=config_eq,
        config_equivalente_nome=config_eq_nome,
        cenario_demanda=cen.codigo,
        despacho=df_disp, resumo_cenarios=df_resumo,
        resumo_esperado={
            'CAPEX_total_R': capex_tot,
            'CAPEX_anualizado_R': capex_anual,
            'OPEX_esperado_R': opex_esp,
            'custo_total_R': obj_val,
            'LCOE_anual_R_kWh': lcoe,
            'demanda_kWh': demanda_total,
            'ENS_kWh': ENS_total,
            'atendimento_pct': atendimento,
            'horas_motor': horas_dsl,
            'partidas_motor': partidas_dsl,
            'consumo_diesel_L': consumo_L,
            'fracao_renovavel_energia': frac_renov,
            'diesel_instalado': diesel_instalado,
            'diesel_usado': diesel_usado,
        },
        participacao=participacao,
        participacao_por_cenario_climatico=participacao_por_s,
        permitir_eolica=permitir_eolica,
        motor_sempre_ligado=motor_sempre_ligado,
        motor_obrigatorio=motor_obrigatorio,
        minimizar_combustivel=minimizar_combustivel,
        diesel_min_frac_demanda=diesel_min_frac_demanda,
        diesel_min_horas_ano=diesel_min_horas_ano,
        epsilon_capex_objetivo=epsilon_capex_objetivo,
        capex_max_R=capex_max_R,
        usar_perdas_no_milp=usar_perdas_no_milp,
        usar_perdas_transformador=usar_perdas_transformador,
        use_r9_backup=use_r9_backup, alpha_r9=alpha_r9,
        usar_restricao_ens_max=usar_restricao_ens_max, ens_max_frac=ens_max_frac,
        permitir_diesel_carregar_bateria=permitir_diesel_carregar_bateria,
    )


def _calcular_participacao_fontes(
    p_solar_dir, p_hid_dir, p_eol_dir, p_dsl_dir,
    p_solar_bat, p_hid_bat, p_eol_bat, p_dsl_bat,
    descarga_total_bat, demanda_total, ENS_total,
) -> ParticipacaoFontes:
    """Decomposicao proporcional da descarga da bateria por fonte primaria.

    Aplicada APOS o MILP, NAO altera a funcao objetivo nem restricoes.
    A bateria NAO aparece como fonte primaria; sua descarga e redistribuida
    proporcionalmente as fontes que a carregaram.
    """
    p = ParticipacaoFontes()
    p.solar_direto_kWh = p_solar_dir
    p.hidro_direto_kWh = p_hid_dir
    p.eolica_direto_kWh = p_eol_dir
    p.diesel_direto_kWh = p_dsl_dir
    p.solar_para_bateria_kWh = p_solar_bat
    p.hidro_para_bateria_kWh = p_hid_bat
    p.eolica_para_bateria_kWh = p_eol_bat
    p.diesel_para_bateria_kWh = p_dsl_bat

    carga_total_bat = p_solar_bat + p_hid_bat + p_eol_bat + p_dsl_bat
    p.carga_bateria_total_kWh = carga_total_bat
    p.descarga_bateria_total_kWh = descarga_total_bat
    perdas = max(0.0, carga_total_bat - descarga_total_bat)
    p.perdas_bateria_kWh = perdas
    if carga_total_bat > 1e-6:
        p.perdas_bateria_pct = 100.0 * perdas / carga_total_bat

    # Redistribuir descarga
    if carga_total_bat > 1e-6:
        p.solar_via_bateria_kWh = descarga_total_bat * p_solar_bat / carga_total_bat
        p.hidro_via_bateria_kWh = descarga_total_bat * p_hid_bat / carga_total_bat
        p.eolica_via_bateria_kWh = descarga_total_bat * p_eol_bat / carga_total_bat
        p.diesel_via_bateria_kWh = descarga_total_bat * p_dsl_bat / carga_total_bat

    # Totais primarios
    p.solar_total_primario_kWh = p.solar_direto_kWh + p.solar_via_bateria_kWh
    p.hidro_total_primario_kWh = p.hidro_direto_kWh + p.hidro_via_bateria_kWh
    p.eolica_total_primario_kWh = p.eolica_direto_kWh + p.eolica_via_bateria_kWh
    p.diesel_total_primario_kWh = p.diesel_direto_kWh + p.diesel_via_bateria_kWh

    p.demanda_total_kWh = demanda_total
    p.demanda_atendida_kWh = demanda_total - ENS_total
    p.ens_kWh = ENS_total
    da = p.demanda_atendida_kWh if p.demanda_atendida_kWh > 1e-6 else 1.0

    # Percentuais sobre demanda atendida
    p.solar_direto_pct_demanda = 100.0 * p.solar_direto_kWh / da
    p.hidro_direto_pct_demanda = 100.0 * p.hidro_direto_kWh / da
    p.eolica_direto_pct_demanda = 100.0 * p.eolica_direto_kWh / da
    p.diesel_direto_pct_demanda = 100.0 * p.diesel_direto_kWh / da
    p.solar_via_bateria_pct_demanda = 100.0 * p.solar_via_bateria_kWh / da
    p.hidro_via_bateria_pct_demanda = 100.0 * p.hidro_via_bateria_kWh / da
    p.eolica_via_bateria_pct_demanda = 100.0 * p.eolica_via_bateria_kWh / da
    p.diesel_via_bateria_pct_demanda = 100.0 * p.diesel_via_bateria_kWh / da
    p.solar_total_primario_pct_demanda = 100.0 * p.solar_total_primario_kWh / da
    p.hidro_total_primario_pct_demanda = 100.0 * p.hidro_total_primario_kWh / da
    p.eolica_total_primario_pct_demanda = 100.0 * p.eolica_total_primario_kWh / da
    p.diesel_total_primario_pct_demanda = 100.0 * p.diesel_total_primario_kWh / da
    p.bateria_caminho_pct_demanda = 100.0 * p.descarga_bateria_total_kWh / da

    # Percentuais sobre carga da bateria
    if carga_total_bat > 1e-6:
        p.solar_para_bateria_pct = 100.0 * p_solar_bat / carga_total_bat
        p.hidro_para_bateria_pct = 100.0 * p_hid_bat / carga_total_bat
        p.eolica_para_bateria_pct = 100.0 * p_eol_bat / carga_total_bat
        p.diesel_para_bateria_pct = 100.0 * p_dsl_bat / carga_total_bat

    # Indicadores agregados
    p.renovavel_total_pct_demanda = (
        p.solar_total_primario_pct_demanda
        + p.hidro_total_primario_pct_demanda
        + p.eolica_total_primario_pct_demanda
    )
    p.diesel_total_pct_demanda = p.diesel_total_primario_pct_demanda

    return p


def _identificar_config_equivalente(
    tem_diesel: bool, tem_fv: bool, tem_bateria: bool,
    tem_eolica: bool, tem_hidro: bool,
) -> Tuple[str, str]:
    """Mapeia a topologia da solucao otima para uma das 30 configs C1-C30.

    USA tem_diesel = (x_dsl > 0), nao (E_dsl > 0). Diesel INSTALADO como
    backup ja conta como "tem_diesel" no mapeamento topologico.

    NUNCA cria C32+. Se topologia nao bate, retorna ("C?", "Topologia nao catalogada").
    """
    try:
        from configuracoes import identificar_equivalente
        equiv = identificar_equivalente(tem_diesel, tem_fv, tem_bateria,
                                         tem_eolica, tem_hidro)
        if equiv:
            return equiv.codigo, equiv.nome
        return "C?", "Topologia nao catalogada"
    except Exception:
        return "C?", "Erro ao identificar"


# ============================================================================
# 8. TABELAS DE PARTICIPACAO DAS FONTES
# ============================================================================

def gerar_tabela_participacao_fontes_por_cenario(
    resultados: Dict[str, ResultadoIntegrado],
) -> pd.DataFrame:
    """Tabela detalhada de participacao por (cenario_demanda, fonte).

    Uma linha por (cenario A/B/C, fonte solar/hidro/eolica/diesel) com
    valores em kWh e percentuais sobre a demanda atendida.
    """
    rows = []
    fontes = ['solar', 'hidro', 'eolica', 'diesel']
    for cen_dem, r in resultados.items():
        if r.status != 'OK' or r.participacao is None:
            continue
        p = r.participacao
        for fonte in fontes:
            rows.append({
                'cenario_demanda': cen_dem,
                'fonte': fonte,
                'direto_kWh': getattr(p, f'{fonte}_direto_kWh'),
                'direto_pct_demanda': getattr(p, f'{fonte}_direto_pct_demanda'),
                'para_bateria_kWh': getattr(p, f'{fonte}_para_bateria_kWh'),
                'para_bateria_pct': getattr(p, f'{fonte}_para_bateria_pct'),
                'via_bateria_kWh': getattr(p, f'{fonte}_via_bateria_kWh'),
                'via_bateria_pct_demanda': getattr(p, f'{fonte}_via_bateria_pct_demanda'),
                'total_primario_kWh': getattr(p, f'{fonte}_total_primario_kWh'),
                'total_primario_pct_demanda': getattr(p, f'{fonte}_total_primario_pct_demanda'),
            })
    return pd.DataFrame(rows)


def gerar_tabela_resumo_participacao_fontes(
    resultados: Dict[str, ResultadoIntegrado],
) -> pd.DataFrame:
    """Tabela resumida com 1 linha por cenario A/B/C."""
    rows = []
    for cen_dem, r in resultados.items():
        if r.status != 'OK' or r.participacao is None:
            continue
        p = r.participacao
        rows.append({
            'cenario_demanda': cen_dem,
            'solar_total_pct': p.solar_total_primario_pct_demanda,
            'hidro_total_pct': p.hidro_total_primario_pct_demanda,
            'eolica_total_pct': p.eolica_total_primario_pct_demanda,
            'diesel_total_pct': p.diesel_total_primario_pct_demanda,
            'renovavel_total_pct': p.renovavel_total_pct_demanda,
            'bateria_caminho_pct': p.bateria_caminho_pct_demanda,
            'demanda_atendida_kWh': p.demanda_atendida_kWh,
            'ens_kWh': p.ens_kWh,
        })
    return pd.DataFrame(rows)


def gerar_tabela_otimizacao_integrada(
    resultados: Dict[str, ResultadoIntegrado],
) -> pd.DataFrame:
    """Tabela de resultados do MILP integrado, 1 linha por cenario de demanda."""
    rows = []
    for cen_dem, r in resultados.items():
        rows.append({
            'cenario_demanda': cen_dem,
            'status': r.status,
            'config_otima': r.config_otima,
            'config_equivalente': r.config_equivalente,
            'config_equivalente_nome': r.config_equivalente_nome,
            'permitir_eolica': r.permitir_eolica,
            'motor_sempre_ligado': r.motor_sempre_ligado,
            'FV_kWp': r.kWp_FV,
            'BAT_kWh': r.kWh_BAT,
            'EOL_kW': r.kW_EOL,
            'HID_kW': r.kW_HID,
            'DSL_kW': r.kW_DSL,
            'diesel_instalado_bool': r.diesel_instalado_bool,
            'diesel_usado_bool': r.diesel_usado_bool,
            'fracao_diesel_energia': r.fracao_diesel_energia,
            'P_dump_kWh_ano': r.P_dump_kWh_ano,
            'diesel_gerado_bruto_kWh': r.diesel_gerado_bruto_kWh,
            'diesel_util_liquido_kWh': r.diesel_util_liquido_kWh,
            'diesel_dump_kWh': r.diesel_dump_kWh,
            'diesel_dump_pct_diesel_gerado': r.diesel_dump_pct_diesel_gerado,
            'litros_diesel_esperados': r.litros_diesel_esperados,
            'economia_combustivel_vs_diesel_puro_L_ano': r.economia_combustivel_vs_diesel_puro_L_ano,
            'economia_combustivel_pct': r.economia_combustivel_pct,
            'usar_perdas_no_milp': r.usar_perdas_no_milp,
            'usar_perdas_transformador': r.usar_perdas_transformador,
            'perdas_eletricas_total_kWh': r.perdas_eletricas_total_kWh,
            'perdas_eletricas_pct_demanda': r.perdas_eletricas_pct_demanda,
            'energia_bruta_total_kWh': r.energia_bruta_total_kWh,
            'energia_liquida_total_kWh': r.energia_liquida_total_kWh,
            'CAPEX_R': r.capex_total_R,
            'CAPEX_anualizado_R': r.capex_anualizado_R,
            'CAPEX_diesel_anualizado_R': r.capex_diesel_anualizado_R,
            'custo_standby_diesel_R_ano': r.custo_standby_diesel_R_ano,
            'custo_anual_R': r.custo_anual_total_R,
            'LCOE_anual_R_kWh': r.LCOE_R_kWh,
            'ENS_kWh': r.ENS_kWh_esperado,
            'atendimento_pct': r.atendimento_pct,
            'horas_diesel': r.horas_diesel_esperadas,
            'partidas_diesel': r.partidas_diesel_esperadas,
            'consumo_diesel_L': r.consumo_diesel_L_esperado,
            'energia_diesel_kWh': r.E_dsl_kWh,
            'fracao_renovavel_energia': r.fracao_renovavel_energia,
            'SOC_min': r.SOC_min_observado,
            'SOC_max': r.SOC_max_observado,
        })
    return pd.DataFrame(rows)




def gerar_tabela_participacao_fontes_por_cenario_climatico(
    resultados: Dict[str, ResultadoIntegrado],
) -> pd.DataFrame:
    """Tabela detalhada de participacao por (cenario_demanda, cenario_climatico, fonte).

    Uma linha por combinacao (A/B/C, S1/S2/S3/S4, solar/hidro/eolica/diesel).
    Permite explicar como a solucao se comporta em cada combinacao climatica.

    Total: 3 cenarios demanda x 4 cenarios climaticos x 4 fontes = 48 linhas.
    """
    rows = []
    fontes = ['solar', 'hidro', 'eolica', 'diesel']
    for cen_dem, r in resultados.items():
        if r.status != 'OK' or r.participacao_por_cenario_climatico is None:
            continue
        for s in CENARIOS_CLIMATICOS:
            p = r.participacao_por_cenario_climatico[s]
            for fonte in fontes:
                rows.append({
                    'cenario_demanda': cen_dem,
                    'cenario_climatico': s,
                    'label_cenario_climatico': LABEL_CENARIO_CLIMATICO[s],
                    'probabilidade_cenario_climatico': PROB_CENARIO_CLIMATICO[s],
                    'fonte': fonte,
                    'direto_kWh': getattr(p, f'{fonte}_direto_kWh'),
                    'direto_pct_demanda_atendida': getattr(p, f'{fonte}_direto_pct_demanda'),
                    'para_bateria_kWh': getattr(p, f'{fonte}_para_bateria_kWh'),
                    'para_bateria_pct': getattr(p, f'{fonte}_para_bateria_pct'),
                    'via_bateria_kWh': getattr(p, f'{fonte}_via_bateria_kWh'),
                    'via_bateria_pct_demanda_atendida': getattr(p, f'{fonte}_via_bateria_pct_demanda'),
                    'total_primario_kWh': getattr(p, f'{fonte}_total_primario_kWh'),
                    'total_primario_pct_demanda_atendida': getattr(p, f'{fonte}_total_primario_pct_demanda'),
                    'demanda_total_kWh': p.demanda_total_kWh,
                    'demanda_atendida_kWh': p.demanda_atendida_kWh,
                    'ens_kWh': p.ens_kWh,
                    'carga_bateria_total_kWh': p.carga_bateria_total_kWh,
                    'descarga_bateria_total_kWh': p.descarga_bateria_total_kWh,
                    'bateria_caminho_pct_demanda': p.bateria_caminho_pct_demanda,
                })
    return pd.DataFrame(rows)


# ============================================================================
# 9. COMPARACAO ENTRE OTIMIZADORES
# ============================================================================

def sensibilidade_alpha_combustivel(
    cen: Cenario,
    p_eco: Optional[ParametrosExergoEconomicos] = None,
    alphas: Optional[List[float]] = None,
    horizonte_anos: int = 15,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    time_limit: float = 60.0,
    verbose: bool = False,
) -> pd.DataFrame:
    """Varre alpha = diesel_min_frac_demanda e mede sensibilidade do otimo.

    Permite responder: "se forcarmos o diesel a cobrir alpha % da demanda
    anual, como mudam o consumo de combustivel, a capacidade FV/BAT e o
    LCOE?". Resultado tipico (Rio Negro, cenario A):
      - alpha=0.05: FV mais alto, BAT maior, menos diesel (mais renovavel).
      - alpha=0.30: FV menor, BAT menor, mais diesel (menos otimo economicamente).

    Parameters
    ----------
    cen : Cenario
        Cenario de demanda (A, B ou C).
    p_eco : ParametrosExergoEconomicos, opcional
        Default: modo_rio_negro().
    alphas : list de float, opcional
        Valores de alpha a varrer. Default: [0.05, 0.10, 0.125, 0.15, 0.20, 0.30].
    time_limit : float
        Tempo limite por ponto (s). Total estimado: ~6 pontos x time_limit.

    Returns
    -------
    pd.DataFrame com colunas: alpha, FV_kWp, BAT_kWh, HID_kW, E_dsl_kWh,
    litros_diesel, economia_pct, CAPEX_R, LCOE_R_kWh, status.
    """
    if p_eco is None:
        p_eco = ParametrosExergoEconomicos.modo_rio_negro()
    if alphas is None:
        alphas = [0.05, 0.10, 0.125, 0.15, 0.20, 0.30]
    linhas = []
    for alpha in alphas:
        if verbose:
            print(f"[Sensib alpha] {cen.codigo}: alpha={alpha}...")
        try:
            r = otimizar_integrado(cen, p_eco, horizonte_anos=horizonte_anos,
                                    bonus_PR_fv=bonus_PR_fv,
                                    diesel_min_frac_demanda=alpha,
                                    time_limit=time_limit,
                                    verbose=False)
            linhas.append({
                'cenario': cen.codigo,
                'alpha': alpha,
                'FV_kWp': r.kWp_FV,
                'BAT_kWh': r.kWh_BAT,
                'HID_kW': r.kW_HID,
                'E_dsl_kWh': r.E_dsl_kWh,
                'litros_diesel': r.litros_diesel_esperados,
                'economia_pct': r.economia_combustivel_pct,
                'CAPEX_R': r.capex_total_R,
                'LCOE_R_kWh': r.LCOE_R_kWh,
                'status': r.status,
            })
        except Exception as e:
            linhas.append({
                'cenario': cen.codigo, 'alpha': alpha,
                'FV_kWp': float('nan'), 'BAT_kWh': float('nan'),
                'HID_kW': float('nan'), 'E_dsl_kWh': float('nan'),
                'litros_diesel': float('nan'), 'economia_pct': float('nan'),
                'CAPEX_R': float('nan'), 'LCOE_R_kWh': float('nan'),
                'status': f'FAIL: {e}',
            })
    return limpar_ruido_dataframe(pd.DataFrame(linhas))


def comparar_otimizadores(
    cenarios: Dict[str, Cenario],
    meteo: Optional[pd.DataFrame] = None,
    p_eco: Optional[ParametrosExergoEconomicos] = None,
    horizonte_anos: int = 15,
    bonus_PR_fv: float = BONUS_PR_FV_PADRAO,
    incluir_horario: bool = True,
    incluir_sazonal_com_r9: bool = True,
    alpha_r9_sazonal: float = 0.125,
    incluir_integrado_sem_eolica: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Compara as 4 formulacoes do projeto:

    1. MILP sazonal SEM R9 (fronteira teorica, 100% renovavel possivel);
    2. MILP sazonal COM R9 (backup mandatorio com alpha=0.125);
    3. MILP integrado (cenarios S1-S4, ENS penalizado);
    4. LP horario 8760h (gold standard).

    Cada linha tem colunas explicitas: usa_R9, alpha_incerteza,
    descricao_modelo, permitir_eolica - para evitar ambiguidade.
    """
    if p_eco is None:
        p_eco = ParametrosExergoEconomicos.modo_rio_negro()

    linhas = []

    def _linha(cod, modelo, descricao, usa_r9, alpha, perm_eolica,
               FV, BAT, EOL, HID, dsl_inst, dsl_usado, E_dsl,
               CAPEX, LCOE, ENS, atend, frac_renov, h_dsl, config_eq):
        return {
            'cenario': cod,
            'modelo': modelo,
            'descricao_modelo': descricao,
            'usa_R9': usa_r9,
            'alpha_incerteza': alpha,
            'permitir_eolica': perm_eolica,
            'FV_kWp': FV, 'BAT_kWh': BAT,
            'EOL_kW': EOL, 'HID_kW': HID,
            'diesel_instalado_bool': dsl_inst,
            'diesel_usado_bool': dsl_usado,
            'energia_diesel_kWh': E_dsl,
            'CAPEX_R': CAPEX,
            'LCOE_R_kWh': LCOE,
            'ENS_kWh': ENS,
            'atendimento_pct': atend,
            'fracao_renovavel_energia': frac_renov,
            'horas_diesel': h_dsl,
            'config_equivalente': config_eq,
        }

    for cod, cen in cenarios.items():
        # ---------- Baseline diesel puro (referencia visual, sem otimizar) ----------
        # Calcula litros, CAPEX e LCOE de um sistema 100% diesel para comparacao.
        demanda_ano = cen.consumo_anual_kWh
        pico_kW = cen.pico_kW
        bsfc = 218.4  # plena carga
        densidade = 0.85
        # Diesel puro: cobre TODA a demanda anual
        litros_ano = demanda_ano * bsfc / 1000.0 / densidade
        custo_combustivel_anual = litros_ano * p_eco.preco_diesel_R_L
        # CAPEX: motor dimensionado para 100% do pico
        capex_dsl = pico_kW * p_eco.capex_diesel_R_kW_efetivo
        # LCOE simplificado: combustivel + CAPEX anualizado/demanda + O&M
        CRF_dsl_simples = 0.10  # aprox para horizonte 15a (taxa real ~5%)
        lcoe_dsl = (custo_combustivel_anual + capex_dsl * CRF_dsl_simples
                     + capex_dsl * p_eco.om_diesel_pct) / demanda_ano
        linhas.append(_linha(
            cod, 'Diesel puro (baseline)',
            'Baseline diesel-only: sem renovaveis, motor cobre 100% da demanda',
            usa_r9=False, alpha=0.0, perm_eolica=False,
            FV=0.0, BAT=0.0, EOL=0.0, HID=0.0,
            dsl_inst=True, dsl_usado=True,
            E_dsl=demanda_ano, CAPEX=capex_dsl, LCOE=lcoe_dsl,
            ENS=0.0, atend=100.0, frac_renov=0.0,
            h_dsl=8760.0, config_eq='C1',
        ))

        # ---------- MILP integrado (novo, com eolica habilitada por default) ----------
        if verbose:
            print(f"[Compar] Cenario {cod}: rodando MILP integrado (com eolica)...")
        r_int = otimizar_integrado(cen, p_eco, horizonte_anos=horizonte_anos,
                                    bonus_PR_fv=bonus_PR_fv,
                                    permitir_eolica=True)
        linhas.append(_linha(
            cod, 'MILP integrado',
            'MILP integrado com cenarios S1-S4, SOC dinamico e ENS penalizado',
            usa_r9=False, alpha=0.0, perm_eolica=True,
            FV=r_int.kWp_FV, BAT=r_int.kWh_BAT, EOL=r_int.kW_EOL, HID=r_int.kW_HID,
            dsl_inst=r_int.diesel_instalado_bool, dsl_usado=r_int.diesel_usado_bool,
            E_dsl=r_int.E_dsl_kWh, CAPEX=r_int.capex_total_R, LCOE=r_int.LCOE_R_kWh,
            ENS=r_int.ENS_kWh_esperado, atend=r_int.atendimento_pct,
            frac_renov=r_int.fracao_renovavel_energia,
            h_dsl=r_int.horas_diesel_esperadas,
            config_eq=r_int.config_equivalente,
        ))

        # ---------- MILP integrado SEM eolica (opcional) ----------
        if incluir_integrado_sem_eolica:
            if verbose:
                print(f"[Compar] Cenario {cod}: rodando MILP integrado SEM eolica...")
            r_int2 = otimizar_integrado(cen, p_eco, horizonte_anos=horizonte_anos,
                                         bonus_PR_fv=bonus_PR_fv,
                                         permitir_eolica=False)
            linhas.append(_linha(
                cod, 'MILP integrado (sem eolica)',
                'MILP integrado com eolica desabilitada (sensibilidade)',
                usa_r9=False, alpha=0.0, perm_eolica=False,
                FV=r_int2.kWp_FV, BAT=r_int2.kWh_BAT, EOL=0.0, HID=r_int2.kW_HID,
                dsl_inst=r_int2.diesel_instalado_bool, dsl_usado=r_int2.diesel_usado_bool,
                E_dsl=r_int2.E_dsl_kWh, CAPEX=r_int2.capex_total_R, LCOE=r_int2.LCOE_R_kWh,
                ENS=r_int2.ENS_kWh_esperado, atend=r_int2.atendimento_pct,
                frac_renov=r_int2.fracao_renovavel_energia,
                h_dsl=r_int2.horas_diesel_esperadas,
                config_eq=r_int2.config_equivalente,
            ))

        # ---------- MILP sazonal SEM R9 (fronteira teorica) ----------
        if meteo is not None:
            try:
                from otimizacao import otimizar_cenario
                if verbose:
                    print(f"[Compar] Cenario {cod}: rodando MILP sazonal SEM R9...")
                r_saz0 = otimizar_cenario(cen, meteo, p_eco,
                                           horizonte_anos=horizonte_anos,
                                           bonus_PR_fv=bonus_PR_fv,
                                           alpha_incerteza=0.0)
                linhas.append(_linha(
                    cod, 'MILP sazonal sem R9',
                    'MILP sazonal sem R9, usado como fronteira teorica (100% renovavel possivel)',
                    usa_r9=False, alpha=0.0, perm_eolica=False,
                    FV=r_saz0.kWp_FV, BAT=r_saz0.kWh_BAT, EOL=r_saz0.kW_EOL, HID=r_saz0.kW_HID,
                    dsl_inst=True, dsl_usado=r_saz0.E_diesel_kWh > 1.0,
                    E_dsl=r_saz0.E_diesel_kWh, CAPEX=r_saz0.CAPEX_otimo_R,
                    LCOE=r_saz0.c_ex_implicito_R_kWh,
                    ENS=0.0, atend=r_saz0.fracao_renovavel_lp * 100.0,
                    frac_renov=r_saz0.fracao_renovavel_lp,
                    h_dsl=r_saz0.horas_diesel_ano,
                    config_eq=r_saz0.config_equivalente,
                ))
            except Exception as e:
                if verbose:
                    print(f"  Erro MILP sazonal sem R9: {e}")

        # ---------- MILP sazonal COM R9 (backup mandatorio) ----------
        if incluir_sazonal_com_r9 and meteo is not None:
            try:
                from otimizacao import otimizar_cenario
                if verbose:
                    print(f"[Compar] Cenario {cod}: rodando MILP sazonal COM R9 (alpha={alpha_r9_sazonal})...")
                r_sazR = otimizar_cenario(cen, meteo, p_eco,
                                           horizonte_anos=horizonte_anos,
                                           bonus_PR_fv=bonus_PR_fv,
                                           alpha_incerteza=alpha_r9_sazonal)
                linhas.append(_linha(
                    cod, 'MILP sazonal com R9',
                    f'MILP sazonal com R9 ativa (alpha={alpha_r9_sazonal}), usado para backup obrigatorio do diesel',
                    usa_r9=True, alpha=alpha_r9_sazonal, perm_eolica=False,
                    FV=r_sazR.kWp_FV, BAT=r_sazR.kWh_BAT, EOL=r_sazR.kW_EOL, HID=r_sazR.kW_HID,
                    dsl_inst=True, dsl_usado=r_sazR.E_diesel_kWh > 1.0,
                    E_dsl=r_sazR.E_diesel_kWh, CAPEX=r_sazR.CAPEX_otimo_R,
                    LCOE=r_sazR.c_ex_implicito_R_kWh,
                    ENS=0.0, atend=r_sazR.fracao_renovavel_lp * 100.0,
                    frac_renov=r_sazR.fracao_renovavel_lp,
                    h_dsl=r_sazR.horas_diesel_ano,
                    config_eq=r_sazR.config_equivalente,
                ))
            except Exception as e:
                if verbose:
                    print(f"  Erro MILP sazonal com R9: {e}")

        # ---------- LP horario 8760h (gold standard) ----------
        if incluir_horario and meteo is not None:
            try:
                from otimizacao_horaria import otimizar_horario
                if verbose:
                    print(f"[Compar] Cenario {cod}: rodando LP horario 8760h...")
                r_hor = otimizar_horario(cen, meteo, p_eco,
                                          horizonte_anos=horizonte_anos,
                                          bonus_PR_fv=bonus_PR_fv)
                linhas.append(_linha(
                    cod, 'LP horario 8760h',
                    'LP horario 8760h, usado como gold standard de validacao',
                    usa_r9=False, alpha=0.0, perm_eolica=False,
                    FV=r_hor.kWp_FV, BAT=r_hor.kWh_BAT, EOL=r_hor.kW_EOL, HID=r_hor.kW_HID,
                    dsl_inst=True, dsl_usado=False,
                    E_dsl=0.0, CAPEX=r_hor.CAPEX_otimo_R,
                    LCOE=r_hor.LCOE_pos_otimo_R_kWh,
                    ENS=r_hor.ENS_kWh_ano,
                    atend=(1.0 - r_hor.ENS_kWh_ano / cen.carga_kW_horaria.sum()) * 100.0,
                    frac_renov=r_hor.fracao_renovavel_lp, h_dsl=0.0,
                    config_eq='C10/C29',
                ))
            except Exception as e:
                if verbose:
                    print(f"  Erro LP horario: {e}")

    return pd.DataFrame(linhas)


# ============================================================================
# 10. __main__: smoke test
# ============================================================================

if __name__ == "__main__":
    from cenarios import construir_cenarios

    cens = construir_cenarios()
    p_eco = ParametrosExergoEconomicos.modo_rio_negro()

    print("=" * 78)
    print("OTIMIZACAO INTEGRADA REFINADA - smoke test")
    print("=" * 78)
    print(f"Cenarios climaticos: {CENARIOS_CLIMATICOS}")
    print(f"Labels: {LABEL_CENARIO_CLIMATICO}")
    print(f"Probabilidades: {PROB_CENARIO_CLIMATICO}")
    print()

    resultados = {}
    for cod in ['A', 'B', 'C']:
        print(f"\n--- Cenario de demanda {cod} ---")
        r = otimizar_integrado(
            cens[cod], p_eco, horizonte_anos=15,
            bonus_PR_fv=1.07, verbose=True, time_limit=120.0,
        )
        resultados[cod] = r
        if r.status != 'OK':
            print(f"  FALHOU: {r.status}")
            continue
        print(f"  config_otima={r.config_otima} | "
              f"config_equivalente={r.config_equivalente} ({r.config_equivalente_nome})")
        print(f"  FV={r.kWp_FV:.2f} kWp | BAT={r.kWh_BAT:.2f} kWh "
              f"| HID={r.kW_HID:.2f} kW | DSL={r.kW_DSL:.1f} kW")
        print(f"  diesel_instalado={r.diesel_instalado_bool} | "
              f"diesel_usado={r.diesel_usado_bool} | "
              f"E_dsl={r.E_dsl_kWh:.0f} kWh/a")
        print(f"  CAPEX={r.capex_total_R/1000:.1f}k | "
              f"LCOE_anual={r.LCOE_R_kWh:.3f} R$/kWh | "
              f"frac_renov={r.fracao_renovavel_energia*100:.1f}%")
        if r.participacao:
            p = r.participacao
            print("  --- Participacao ---")
            print(f"  Solar:  dir={p.solar_direto_pct_demanda:.1f}% "
                  f"viaB={p.solar_via_bateria_pct_demanda:.1f}% "
                  f"tot={p.solar_total_primario_pct_demanda:.1f}%")
            print(f"  Hidro:  dir={p.hidro_direto_pct_demanda:.1f}% "
                  f"viaB={p.hidro_via_bateria_pct_demanda:.1f}% "
                  f"tot={p.hidro_total_primario_pct_demanda:.1f}%")
            print(f"  Eol:    dir={p.eolica_direto_pct_demanda:.1f}% "
                  f"viaB={p.eolica_via_bateria_pct_demanda:.1f}% "
                  f"tot={p.eolica_total_primario_pct_demanda:.1f}%")
            print(f"  Diesel: dir={p.diesel_direto_pct_demanda:.1f}% "
                  f"viaB={p.diesel_via_bateria_pct_demanda:.1f}% "
                  f"tot={p.diesel_total_primario_pct_demanda:.1f}%")
            print(f"  Renovavel total: {p.renovavel_total_pct_demanda:.1f}% | "
                  f"Bateria caminho: {p.bateria_caminho_pct_demanda:.1f}%")
