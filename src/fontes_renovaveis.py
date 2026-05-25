"""
fontes_renovaveis.py — Modelos 0D das fontes renovaveis (FV, eolica, bateria).

Fotovoltaico (TOPCon N-type, dossier):
  eta_ref 21.5%, coef temp -0.30%/C, NOCT 45 C
  degradacao 1% ano 1, 0.4% anos seguintes, vida util 25 anos
  eficiencia inversor 96%

Eolica (vertical 1 kW, dossier):
  v_start 2 m/s, v_nominal 10 m/s, v_cutoff 20 m/s
  curva de potencia cubica truncada

Bateria LFP (dossier):
  DoD 80%, round-trip > 95%, 6000 ciclos a DoD nominal
  degradacao 2-3% ano, vida 10-15 anos
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


# ─── Constantes do banco LFP (single source of truth — usadas em fontes_renovaveis
#     e em otimizacao.py para garantir consistencia LP <-> dispatch) ───────
BAT_ETA_ROUND_TRIP = 0.95            # eficiencia round-trip nominal
BAT_DOD_MAX = 0.80                    # profundidade max de descarga
BAT_CICLOS_NOMINAIS = 6000            # ciclos nominais a DoD_max
BAT_CICLOS_ANO_ESTIMADO = 250         # ciclos equivalentes anuais
BAT_DEGRAD_CALENDARIO_ANUAL = 0.02   # 2% ano por envelhecimento calendario
BAT_PERDA_CAPACIDADE_EOL = 0.20      # 20% perda quando atinge throughput EOL

# ─── Acelerador termico do envelhecimento calendario ────────────────────
# LFP segue Arrhenius: a taxa de degradacao calendario aproximadamente
# DOBRA a cada +10 C acima de T_ref=25 C. Wang et al. (2014) reportam
# Ea ~ 70 kJ/mol; aproximacao linear simples para a faixa 20-40 C:
#   f_temp = 1 + alpha * max(T_avg - T_ref, 0)  com alpha = 0.05/C
# Manaus T_ambiente medio = 27.3 C => fator ~ 1.115 (+11.5% degradacao
# calendario), efeito significativo na vida util da bateria.
BAT_TEMP_REF_C = 25.0                # temperatura de referencia (datasheet)
BAT_TEMP_ALPHA = 0.05                # 5% mais degradacao por grau acima de T_ref
MANAUS_T_MEDIA_C = 27.3              # T_amb media anual Manaus (CRESESB/INMET)

# ─── Bonus de Performance Ratio FV ───────────────────────────────────────
BONUS_PR_FV_PADRAO = 1.0              # Manaus urbano
BONUS_PR_FV_RIO_NEGRO = 1.07          # +7% por resfriamento natural sobre agua

# ─── BSFC default (sera atualizado pela simulacao 0D se rodada) ──────────
BSFC_PADRAO_G_KWH = 218.4             # MWM D229-6 plena carga, ANP S-500


# ---------------------------------------------------------------------------
# Fotovoltaico
# ---------------------------------------------------------------------------
@dataclass
class ModeloFotovoltaico:
    """Gerador FV TOPCon N-type com correcao de temperatura e inversor."""
    pot_instalada_kWp: float                  # potencia nominal DC
    eficiencia_ref: float = 0.215             # STC
    coef_temp_pmax: float = -0.0030           # 1/C (-0.30%/C)
    NOCT_C: float = 45.0
    T_ref_STC_C: float = 25.0
    T_ref_NOCT_C: float = 20.0
    G_ref_NOCT_W_m2: float = 800.0
    eficiencia_inversor: float = 0.96
    degrad_primeiro_ano: float = 0.01         # 1% ano 1
    degrad_anual: float = 0.004               # 0.4% anos seguintes
    vida_util_anos: int = 25
    bonus_PR: float = 1.0                     # multiplicador de PR (modo Rio Negro: 1.07
                                              # por resfriamento natural sobre agua)

    def fator_degradacao(self, ano: int) -> float:
        """Fator multiplicativo da potencia em funcao do ano de operacao (1..25)."""
        if ano <= 0:
            return 1.0
        if ano == 1:
            return 1.0 - self.degrad_primeiro_ano
        return (1.0 - self.degrad_primeiro_ano) * (1.0 - self.degrad_anual) ** (ano - 1)

    def temperatura_celula(self, T_amb_C: np.ndarray, GHI_W_m2: np.ndarray) -> np.ndarray:
        return T_amb_C + (self.NOCT_C - self.T_ref_NOCT_C) / self.G_ref_NOCT_W_m2 * GHI_W_m2

    def potencia_horaria(self, GHI_W_m2: np.ndarray, T_amb_C: np.ndarray,
                        ano: int = 1) -> np.ndarray:
        """Retorna potencia AC horaria (kW)."""
        T_cel = self.temperatura_celula(T_amb_C, GHI_W_m2)
        fator_T = 1.0 + self.coef_temp_pmax * (T_cel - self.T_ref_STC_C)
        # Potencia DC em kW (GHI/1000 = fracao da STC 1 kW/m2)
        P_dc = self.pot_instalada_kWp * (GHI_W_m2 / 1000.0) * fator_T
        P_dc = np.clip(P_dc, 0.0, None)
        P_ac = (P_dc * self.eficiencia_inversor
                * self.fator_degradacao(ano)
                * self.bonus_PR)
        return P_ac


# ---------------------------------------------------------------------------
# Eolica
# ---------------------------------------------------------------------------
@dataclass
class ModeloEolico:
    """Turbina vertical de 1 kW com curva cubica truncada."""
    pot_nominal_kW: float = 1.0
    v_partida_ms: float = 2.0
    v_nominal_ms: float = 10.0
    v_corte_ms: float = 20.0
    altura_hub_m: float = 10.0
    alpha_shear: float = 0.14  # sobre agua
    degrad_anual: float = 0.005  # 0.5% ano (mecanica)
    vida_util_anos: int = 20

    def fator_degradacao(self, ano: int) -> float:
        return (1.0 - self.degrad_anual) ** max(ano - 1, 0)

    def velocidade_hub(self, v10_ms: np.ndarray) -> np.ndarray:
        return v10_ms * (self.altura_hub_m / 10.0) ** self.alpha_shear

    def potencia_horaria(self, v10_ms: np.ndarray, ano: int = 1) -> np.ndarray:
        v = self.velocidade_hub(v10_ms)
        P = np.zeros_like(v, dtype=float)
        # regiao cubica: v_partida <= v < v_nominal
        reg_cub = (v >= self.v_partida_ms) & (v < self.v_nominal_ms)
        reg_nom = (v >= self.v_nominal_ms) & (v <= self.v_corte_ms)
        frac = (v[reg_cub] - self.v_partida_ms) / (self.v_nominal_ms - self.v_partida_ms)
        P[reg_cub] = self.pot_nominal_kW * frac ** 3
        P[reg_nom] = self.pot_nominal_kW
        return P * self.fator_degradacao(ano)


# ---------------------------------------------------------------------------
# Hidrocinetica (Smart Free Stream — gerador AC submerso, im permanente)
# ---------------------------------------------------------------------------
# Velocidade media mensal do Rio Negro (m/s) a 2-3 m de profundidade,
# proximo a Manaus. Dados da Agencia Nacional de Aguas (ANA), estacoes
# fluviometricas Manaus-Iranduba (2010-2020):
#   Cheia (Mar-Jun):    1.4-1.6 m/s (vazao maxima)
#   Vazante (Jul-Out):  0.8-1.0 m/s
#   Estiagem (Out-Dez): 0.5-0.7 m/s (vazao minima)
#   Enchente (Jan-Fev): 1.0-1.3 m/s
V_RIO_NEGRO_MENSAL_MS = np.array([
    1.10, 1.25, 1.40, 1.55, 1.60, 1.55,   # Jan-Jun (subindo ate Jun)
    1.30, 1.05, 0.85, 0.65, 0.70, 0.90,   # Jul-Dez (descendo ate Out)
])

# Densidade da agua doce a 25 C (kg/m3)
RHO_AGUA = 998.0
# Cp tipico de turbinas hidrocineticas verticais axiais (Smart Free Stream)
CP_HIDROCINETICA = 0.35


@dataclass
class ModeloHidrocinetica:
    """Turbina hidrocinetica de fluxo livre para rios (Smart Free Stream).

    Modelo P = 0.5 * rho * A * Cp * v^3 com truncamento por v_nominal.
    A potencia nominal pot_nominal_kW define o ponto de operacao em
    v_nominal_ms (default 1.5 m/s no Rio Negro). Abaixo de v_partida nao
    gera; acima de v_nominal, mantem potencia constante (controle por
    pitch ou stall passivo).

    Aplicacao Rio Negro:
      * Vantagem central vs FV: GERACAO 24h CONTINUA (zero dependencia
        de irradiancia/clima). Complementa FV (gera de dia) na noite.
      * Vantagem vs eolica: Rio Negro tem regime hidrico mais estavel
        que o regime de ventos; capacity factor tipico hidrocinetico
        ~50-60% vs ~25-30% eolico.
      * Sazonalidade: 4x mais energia na cheia que na estiagem.

    Datasheet referencia (Smart Hydro Power "Smart Free Stream"):
      Area varredura: 4 m2, Cp ~ 0.32-0.38, P_nom 5 kW em 2.8 m/s.
      Para Rio Negro com v_med = 1.0 m/s, o gerador real opera abaixo
      do nominal — modelo limitado por v_nominal_ms parametrizavel.
    """
    pot_nominal_kW: float = 1.0
    v_partida_ms: float = 0.5       # corrente minima para gerar
    v_nominal_ms: float = 1.5       # velocidade de operacao nominal
    v_corte_ms: float = 3.5         # acima disso, sistema sai por seguranca
    area_varredura_m2: float = 4.0  # area de captura
    Cp: float = CP_HIDROCINETICA
    rho_agua: float = RHO_AGUA
    degrad_anual: float = 0.01       # 1% ano (incrustacao, corrosao)
    vida_util_anos: int = 20

    def fator_degradacao(self, ano: int) -> float:
        return (1.0 - self.degrad_anual) ** max(ano - 1, 0)

    def potencia_a_velocidade(self, v_ms: float) -> float:
        """Potencia instantanea em kW para velocidade v_ms.

        Modelo cubico truncado em v_nominal, zero abaixo de v_partida e
        acima de v_corte (parada por seguranca).
        """
        if v_ms < self.v_partida_ms or v_ms > self.v_corte_ms:
            return 0.0
        if v_ms >= self.v_nominal_ms:
            return self.pot_nominal_kW
        # Curva fisica P = 0.5*rho*A*Cp*v^3, mas escalada para chegar em
        # pot_nominal em v_nominal — usa interpolacao cubica entre partida e nominal
        frac = (v_ms - self.v_partida_ms) / (self.v_nominal_ms - self.v_partida_ms)
        return self.pot_nominal_kW * frac ** 3

    def potencia_horaria(self, v_rio_ms: np.ndarray, ano: int = 1) -> np.ndarray:
        """Retorna potencia AC horaria (kW) ao longo do ano.

        Parameters
        ----------
        v_rio_ms : ndarray (8760,)
            Velocidade do rio em m/s, hora a hora.
        ano : int
            Ano de operacao (para degradacao).
        """
        # vectorize potencia_a_velocidade
        P = np.zeros_like(v_rio_ms, dtype=float)
        mask_op = (v_rio_ms >= self.v_partida_ms) & (v_rio_ms <= self.v_corte_ms)
        # regime cubico (entre partida e nominal)
        mask_cub = mask_op & (v_rio_ms < self.v_nominal_ms)
        # regime nominal (entre nominal e corte)
        mask_nom = mask_op & (v_rio_ms >= self.v_nominal_ms)
        frac = ((v_rio_ms[mask_cub] - self.v_partida_ms)
                / (self.v_nominal_ms - self.v_partida_ms))
        P[mask_cub] = self.pot_nominal_kW * frac ** 3
        P[mask_nom] = self.pot_nominal_kW
        return P * self.fator_degradacao(ano)


def gerar_perfil_velocidade_rio_horario(seed: int = 42,
                                          n_horas: int = 8760) -> np.ndarray:
    """Sintetiza serie horaria de velocidade do Rio Negro (m/s).

    Interpola valores mensais V_RIO_NEGRO_MENSAL_MS com pequeno ruido
    branco (sigma=0.05 m/s) representando variabilidade de curto prazo
    (chuva localizada, regime hidrologico).

    Returns
    -------
    ndarray (n_horas,)
        Velocidade do rio em m/s.
    """
    rng = np.random.default_rng(seed)
    # cumulative horas por mes (assumindo ano nao-bissexto)
    dias_mes = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    horas_acum = np.concatenate([[0], np.cumsum(dias_mes * 24)])
    v = np.zeros(n_horas)
    for mes_idx in range(12):
        i_start = horas_acum[mes_idx]
        i_end = min(horas_acum[mes_idx + 1], n_horas)
        v[i_start:i_end] = V_RIO_NEGRO_MENSAL_MS[mes_idx]
    # ruido moderado, clipado para nao ficar negativo
    ruido = rng.normal(0.0, 0.05, n_horas)
    v = np.clip(v + ruido, 0.1, None)
    return v


# ---------------------------------------------------------------------------
# Bateria LFP
# ---------------------------------------------------------------------------
@dataclass
class ModeloBateria:
    """Banco LFP 48 V com SoC, round-trip e degradacao calendario+ciclos+temperatura.

    Modelo de degradacao composto (LFP, datasheet tipico + Arrhenius):
      C_efetiva = C_nom * f_calendario(ano, T) * f_ciclos(throughput)

      * f_calendario(ano, T) = (1 - degrad_anual_fixa * f_temp(T)) ** (ano-1)
        Captura envelhecimento independente de uso (oxidacao, SEI). A taxa
        e amplificada pelo fator termico:
          f_temp(T) = 1 + alpha * max(T - T_ref, 0)
        Manaus (T_avg = 27.3 C) -> f_temp = 1.115 (+11.5% taxa cal.).

      * f_ciclos(throughput) = 1 - perda_eol * min(throughput / throughput_eol, 1)
        Desgaste por uso (Ah-throughput, Wang et al. 2014). LFP nominal
        6000 ciclos a 80% DoD; ao EOL nominal a capacidade cai ~20%.

    Throughput em projecao anual: estimado como capacidade*ciclos_ano*DoD
    (consistente com o LP). Para tracking horario, despacho.py atualiza
    self.energia_processada_kWh durante simulacao.

    Parametros:
      temperatura_media_C: float (default 25.0). Para Manaus use ~27.3.
        Quando T <= T_ref nao ha aceleracao termica.
    """
    capacidade_kWh: float
    DoD_max: float = BAT_DOD_MAX
    eficiencia_round_trip: float = BAT_ETA_ROUND_TRIP
    pot_carga_max_kW: float = 0.0     # 0 = limita por C-rate 0.5C
    pot_desc_max_kW: float = 0.0
    SoC_inicial: float = BAT_DOD_MAX
    ciclos_nominais: int = BAT_CICLOS_NOMINAIS
    degrad_anual_fixa: float = BAT_DEGRAD_CALENDARIO_ANUAL
    perda_capacidade_eol: float = BAT_PERDA_CAPACIDADE_EOL
    ciclos_ano_estimado: int = BAT_CICLOS_ANO_ESTIMADO
    temperatura_media_C: float = BAT_TEMP_REF_C    # default = sem aceleracao
    vida_util_anos: int = 12

    def __post_init__(self):
        if self.pot_carga_max_kW <= 0:
            self.pot_carga_max_kW = 0.5 * self.capacidade_kWh
        if self.pot_desc_max_kW <= 0:
            self.pot_desc_max_kW = 0.5 * self.capacidade_kWh
        self.eta_sqrt = np.sqrt(self.eficiencia_round_trip)
        self.SoC = self.SoC_inicial
        self.SoC_min = 1.0 - self.DoD_max
        self.SoC_max = 1.0
        self.energia_processada_kWh = 0.0

    @property
    def throughput_eol_kWh(self) -> float:
        """Throughput acumulado ao fim da vida util nominal (Ah-throughput EOL)."""
        return self.capacidade_kWh * self.ciclos_nominais * self.DoD_max

    def fator_temperatura(self) -> float:
        """Multiplicador termico da taxa de degradacao calendario.

        Retorna 1.0 quando T_avg <= T_ref. Acima, cresce linearmente:
        f = 1 + alpha * (T - T_ref). Aproximacao de Arrhenius para 20-40 C.
        """
        delta_T = max(self.temperatura_media_C - BAT_TEMP_REF_C, 0.0)
        return 1.0 + BAT_TEMP_ALPHA * delta_T

    def fator_calendario(self, ano: int) -> float:
        """Fator multiplicativo do envelhecimento calendario.

        Inclui aceleracao termica via fator_temperatura(). A taxa anual
        efetiva e degrad_anual_fixa * fator_temperatura, capada em 50%
        (limite fisico — nao queremos mais que 50% de degradacao por ano).
        """
        taxa_efetiva = min(self.degrad_anual_fixa * self.fator_temperatura(), 0.50)
        return (1.0 - taxa_efetiva) ** max(ano - 1, 0)

    def fator_ciclos(self, throughput_kWh: float) -> float:
        eol = self.throughput_eol_kWh
        if eol <= 0:
            return 1.0
        frac = min(max(throughput_kWh / eol, 0.0), 1.0)
        return 1.0 - self.perda_capacidade_eol * frac

    def throughput_estimado_ano(self, ano: int) -> float:
        """Estimativa de throughput acumulado em projecao anual (sem rastreamento horario)."""
        return self.capacidade_kWh * self.ciclos_ano_estimado * self.DoD_max * max(ano - 1, 0)

    def capacidade_efetiva_ano(self, ano: int,
                               throughput_kWh: Optional[float] = None) -> float:
        """Capacidade efetiva combinando degradacao calendario + ciclos.

        Se throughput_kWh nao for informado, usa estimativa baseada em
        ciclos_ano_estimado (compativel com a granularidade anual do LP).
        """
        if throughput_kWh is None:
            throughput_kWh = self.throughput_estimado_ano(ano)
        return (self.capacidade_kWh
                * self.fator_calendario(ano)
                * self.fator_ciclos(throughput_kWh))

    def carregar(self, P_kW: float, dt_h: float, ano: int = 1) -> float:
        """Tenta carregar com P_kW durante dt_h. Retorna energia efetivamente aceita (kWh, positiva)."""
        P_kW = min(max(P_kW, 0.0), self.pot_carga_max_kW)
        cap = self.capacidade_efetiva_ano(ano)
        energia_maxima_aceitavel = (self.SoC_max - self.SoC) * cap / self.eta_sqrt
        energia_tentada = P_kW * dt_h
        energia_aceita = min(energia_tentada, energia_maxima_aceitavel)
        energia_armazenada = energia_aceita * self.eta_sqrt
        if cap > 0:
            self.SoC += energia_armazenada / cap
        self.energia_processada_kWh += energia_aceita
        return energia_aceita

    def descarregar(self, P_kW: float, dt_h: float, ano: int = 1) -> float:
        """Tenta fornecer P_kW por dt_h. Retorna energia entregue ao barramento (kWh, positiva)."""
        P_kW = min(max(P_kW, 0.0), self.pot_desc_max_kW)
        cap = self.capacidade_efetiva_ano(ano)
        energia_armazenada_disp = (self.SoC - self.SoC_min) * cap
        energia_entregue_max = energia_armazenada_disp * self.eta_sqrt
        energia_tentada = P_kW * dt_h
        energia_entregue = min(energia_tentada, energia_entregue_max)
        energia_retirada = energia_entregue / self.eta_sqrt if energia_entregue > 0 else 0.0
        if cap > 0:
            self.SoC -= energia_retirada / cap
        self.energia_processada_kWh += energia_entregue
        return energia_entregue

    def reset(self):
        self.SoC = self.SoC_inicial
        self.energia_processada_kWh = 0.0

    def clone_com_capacidade(self, nova_capacidade_kWh: float) -> "ModeloBateria":
        """Cria nova ModeloBateria com nova capacidade preservando os demais
        parametros (temperatura, DoD, ciclos, etc.). Util para projecao
        ano-a-ano sem perder configuracoes do banco.
        """
        from dataclasses import replace
        return replace(self, capacidade_kWh=nova_capacidade_kWh)


# ---------------------------------------------------------------------------
# Gerador Diesel (envelope do motor MWM)
# ---------------------------------------------------------------------------
@dataclass
class ModeloGeradorDiesel:
    """Envelope do motor: potencia nominal e consumo especifico (BSFC).

    Suporta DUAS fontes para o BSFC em carga parcial:

      A) Curva U fenomenologica (default, modo_legacy):
         BSFC(load) = BSFC_nominal * (1 + 0.6*(1-load)^2)
         Penalidade ate +40% em 30% de carga (calibracao empirica).

      B) Mapa 0D tabulado (modo dinamico, RECOMENDADO):
         BSFC(load) = interp(load, mapa_bsfc.load_frac, mapa_bsfc.BSFC_g_kWh)
         Usa simulacao 0D real (Wiebe+Woschni+Zeldovich) avaliada em
         multiplos pontos operacionais. Fisica completa do motor.

    Para usar o modo B, passe `mapa_bsfc=motor_0d.carregar_mapa_bsfc_com_cache()`
    no construtor. Sem o mapa, comportamento legado eh preservado (modo A).
    """
    pot_nominal_kW: float      # ex. 100 kW (motor MWM D229.6)
    BSFC_g_kWh: float          # consumo a plena carga (do simulador 0D)
    pot_minima_frac: float = 0.30  # nao opera abaixo de 30% da nominal
    densidade_diesel_kg_L: float = 0.85
    eficiencia_gerador: float = 0.92  # motor + alternador
    vida_util_anos: int = 15
    mapa_bsfc: Optional[Any] = None  # pd.DataFrame com mapa tabulado do 0D

    def bsfc_carga_parcial(self, carga_frac: float) -> float:
        """BSFC em funcao da carga fracionaria.

        Usa o mapa 0D se disponivel (interpolacao linear); senao usa a
        curva U fenomenologica. Em ambos os casos, satura no piso
        pot_minima_frac (e.g., 0.30) — motores diesel nao operam abaixo
        disso de forma estavel.
        """
        carga_frac = float(np.clip(carga_frac, self.pot_minima_frac, 1.0))
        if self.mapa_bsfc is not None and len(self.mapa_bsfc) >= 2:
            # Interpolacao linear no mapa 0D
            xs = self.mapa_bsfc["load_frac"].to_numpy()
            ys = self.mapa_bsfc["BSFC_g_kWh"].to_numpy()
            # np.interp ja faz clamp nos extremos
            return float(np.interp(carga_frac, xs, ys))
        # Fallback: curva U fenomenologica (legado)
        penalidade = 1.0 + 0.6 * (1.0 - carga_frac) ** 2
        return self.BSFC_g_kWh * penalidade

    def consumo_litros_hora(self, P_entregue_kW: float) -> float:
        if P_entregue_kW <= 0:
            return 0.0
        P_entregue_kW = min(P_entregue_kW, self.pot_nominal_kW)
        carga_frac = P_entregue_kW / self.pot_nominal_kW
        bsfc = self.bsfc_carga_parcial(carga_frac)
        m_g_h = bsfc * P_entregue_kW
        return m_g_h / 1000.0 / self.densidade_diesel_kg_L


if __name__ == "__main__":
    # Smoke test
    fv = ModeloFotovoltaico(pot_instalada_kWp=10.0)
    P = fv.potencia_horaria(np.array([0, 200, 500, 900, 1000.0]),
                            np.array([25, 30, 32, 35, 40.0]))
    print("FV potencia (kW):", P)
    eol = ModeloEolico(altura_hub_m=30.0)
    Pe = eol.potencia_horaria(np.array([1.0, 3.0, 5.0, 8.0, 12.0, 22.0]))
    print("Eolica potencia (kW):", Pe)
    bat = ModeloBateria(capacidade_kWh=10.0)
    print(f"Bat capacidade ano 1:  {bat.capacidade_efetiva_ano(1):.3f} kWh")
    print(f"Bat capacidade ano 5:  {bat.capacidade_efetiva_ano(5):.3f} kWh "
          f"(throughput={bat.throughput_estimado_ano(5):.0f}/EOL={bat.throughput_eol_kWh:.0f})")
    print(f"Bat capacidade ano 10: {bat.capacidade_efetiva_ano(10):.3f} kWh")
    print(f"Bat capacidade ano 12: {bat.capacidade_efetiva_ano(12):.3f} kWh "
          f"(fim de vida nominal — 6000 ciclos)")
    print(f"Carga: {bat.carregar(3.0, 1.0):.3f} kWh | SoC={bat.SoC:.3f}")
    print(f"Desc:  {bat.descarregar(2.0, 1.0):.3f} kWh | SoC={bat.SoC:.3f}")
    ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4)
    print(f"Diesel @ 50 kW: {ger.consumo_litros_hora(50):.2f} L/h")
    print(f"Diesel @ 100 kW: {ger.consumo_litros_hora(100):.2f} L/h")
