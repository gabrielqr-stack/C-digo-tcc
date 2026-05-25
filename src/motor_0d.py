"""
motor_0d.py — Simulador 0D do motor MWM D229-6 (aspirado) para aplicacao em
flutuantes amazonicos.

Refatorado a partir de Simulador0D_uv.ipynb. Mantem:
  - Classes: ParametrosMotor, ParametrosCombustivel, ParametrosCombustao
  - Funcoes: calcular_volume, fracao_queimada_dupla_wiebe, woschni_heat_transfer_coeff,
             cylinder_area, calcular_trabalho_indicado
  - Modelo NOx Zeldovich manual (Heywood)
  - Classe SimuladorMotorDiesel com simular_ciclo() e analisar_desempenho_e_emissoes()

Calibracao MWM D229.6 aspirado (dossier):
  bore 102 mm, stroke 120 mm, biela 198 mm, RC 17.0, 6 cil, 2000 RPM
  inicio de injecao 23 graus APMS (antes do PMS)
  alvos: p_max 70-90 bar, eta_i 38-44%

Flag USAR_BLEND: quando False (default), o blend de biodiesel e fixado em 0%.
Codigo de blend preservado para comparacoes futuras.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

try:
    import cantera as ct
    CANTERA_OK = True
except Exception:
    CANTERA_OK = False

# ---------------------------------------------------------------------------
# Constantes globais
# ---------------------------------------------------------------------------
USAR_BLEND: bool = False  # Flag de projeto: diesel puro por default

R_UNIVERSAL = 8314.0  # J/(kmol.K)

# Admissao em embarcacao amazonica: ar quente, pressao ambiente
P_ADM = 101325.0
T_ADM = 308.15  # ~35 C

# Parede vista pelos gases (camisa refrigerada por agua de rio)
T_PAREDE = 440.0  # K


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ParametrosMotor:
    """Geometria e regime do MWM D229-6 aspirado."""
    diametro: float = 0.102
    curso: float = 0.120
    biela: float = 0.198
    taxa_compressao: float = 17.0
    n_cilindros: int = 6
    rotacao: float = 2000.0

    @property
    def volume_deslocado(self) -> float:
        return (np.pi / 4.0) * self.diametro ** 2 * self.curso

    @property
    def volume_folga(self) -> float:
        return self.volume_deslocado / (self.taxa_compressao - 1.0)

    @property
    def velocidade_media_pistao(self) -> float:
        return 2 * self.curso * (self.rotacao / 60.0)


@dataclass
class ParametrosCombustivel:
    """Combustivel. Por default diesel puro (blend=0) — controlado por USAR_BLEND."""
    percentual_biodiesel: float = 0.0
    PCI_diesel: float = 42.5e6
    PCI_biodiesel: float = 38.0e6
    lambda_ar: float = 1.30

    def __post_init__(self):
        if not USAR_BLEND:
            self.percentual_biodiesel = 0.0

    @property
    def AFR_estequiometrico(self) -> float:
        f_b = self.percentual_biodiesel / 100.0
        f_d = 1.0 - f_b
        AFR_d, AFR_b = 14.94, 12.50
        if f_b == 0:
            return AFR_d
        if f_d == 0:
            return AFR_b
        return 1.0 / ((f_b / AFR_b) + (f_d / AFR_d))

    @property
    def PCI_blend(self) -> float:
        f_b = self.percentual_biodiesel / 100.0
        return (1.0 - f_b) * self.PCI_diesel + f_b * self.PCI_biodiesel


@dataclass
class ParametrosCombustao:
    """Wiebe dupla. Inicio de injecao 23 APMS (manual MWM D229.6); com atraso
    de ignicao de ~15 graus (T_adm 35 C + atmosfera amazonica umida alonga o
    atraso em ~2 graus vs condicao padrao), o inicio efetivo da combustao
    (theta_inj da Wiebe) fica em torno de -8 graus BTDC.
    """
    theta_inj: float = -8.0
    theta_inj_bico: float = -23.0  # timing do bico (manual MWM)
    a_wiebe1: float = 5.0
    m_wiebe1: float = 0.5
    duracao_comb1: float = 20.0
    beta1: float = 0.3
    a_wiebe2: float = 5.0
    m_wiebe2: float = 1.5
    duracao_comb2: float = 45.0
    beta2: float = 0.7


@dataclass
class AnaliseCompleta:
    potencia_kW: float
    torque_Nm: float
    bsfc_g_kWh: float
    eficiencia_termica: float
    p_max_bar: float
    T_max_K: float
    theta_p_max_deg: float
    IMEP_bar: float
    BMEP_bar: float
    FMEP_bar: float
    eta_i_percent: float
    eta_m_percent: float
    Q_total_J: float
    Q_parede_J: float
    W_ciclo_J: float
    perda_termica_percent: float
    NOx_ppm: float
    CO2_g_kWh: float
    Soot_index: float
    P_ciclo_Pa: Optional[np.ndarray] = field(default=None, repr=False)
    V_ciclo_m3: Optional[np.ndarray] = field(default=None, repr=False)
    Theta_ciclo_deg: Optional[np.ndarray] = field(default=None, repr=False)
    T_ciclo_K: Optional[np.ndarray] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Funcoes auxiliares — cinematica e combustao
# ---------------------------------------------------------------------------
def calcular_volume(theta_graus: float, motor: ParametrosMotor) -> float:
    theta_rad = np.radians(theta_graus)
    R = motor.curso / 2.0
    Vc = motor.volume_folga
    x = (R + motor.biela - R * np.cos(theta_rad)
         - np.sqrt(motor.biela ** 2 - (R * np.sin(theta_rad)) ** 2))
    return Vc + (np.pi / 4.0) * motor.diametro ** 2 * x


def fracao_queimada_dupla_wiebe(theta: float, comb: ParametrosCombustao) -> float:
    theta_rel = theta - comb.theta_inj
    if theta_rel < 0:
        return 0.0
    ksi1 = min(theta_rel / comb.duracao_comb1, 1.0)
    xb1 = comb.beta1 * (1.0 - np.exp(-comb.a_wiebe1 * ksi1 ** (comb.m_wiebe1 + 1)))
    ksi2 = min(theta_rel / comb.duracao_comb2, 1.0)
    xb2 = comb.beta2 * (1.0 - np.exp(-comb.a_wiebe2 * ksi2 ** (comb.m_wiebe2 + 1)))
    return min(xb1 + xb2, 1.0)


def woschni_heat_transfer_coeff(p_Pa: float, T_K: float, U_p_m_per_s: float,
                                B_m: float, is_combustion: bool = False) -> float:
    p_kPa = max(p_Pa / 1000.0, 0.1)
    T_safe = max(T_K, 300.0)
    C1 = 6.18 if is_combustion else 2.28
    w = C1 * U_p_m_per_s
    h = 3.26 * (B_m ** -0.2) * (p_kPa ** 0.8) * (T_safe ** -0.55) * (w ** 0.8)
    # F_calib 2.3 ajustado para MWM D229.6 aspirado (B=102mm, razao A/V elevada,
    # refrigeracao por agua de rio ~440K). Valor enquadra P_max, eta_i e ISFC
    # simultaneamente nas faixas do dossier (70-90 bar, 38-44%, 200-260 g/kWh).
    F_calib = 2.3
    h = h * F_calib
    return max(h, 50.0)


def cylinder_area(B_m: float, V_m3: float, V_c_m3: float) -> float:
    A_p = (np.pi / 4.0) * B_m ** 2
    h_cil = max(0.0, (V_m3 - V_c_m3) / A_p)
    A_wall = np.pi * B_m * h_cil
    return 2.0 * A_p + A_wall


def calcular_trabalho_indicado(p_Pa: np.ndarray, V_m3: np.ndarray) -> float:
    return float(np.trapezoid(p_Pa, V_m3))


# ---------------------------------------------------------------------------
# Emissoes
# ---------------------------------------------------------------------------
def estimar_nox_correlacao(T_max_K: float, p_max_bar: float, lambda_excess: float) -> float:
    k = 50.0
    T_ref = 2200.0
    delta_T = 400.0
    p_ref = 100.0
    alpha = 0.8
    f_temp = math.exp((T_max_K - T_ref) / delta_T)
    f_press = (p_max_bar / p_ref) ** alpha
    lambda_opt = 1.1
    sigma = 0.4
    f_lambda = math.exp(-((lambda_excess - lambda_opt) ** 2) / (2 * sigma ** 2))
    return max(k * f_temp * f_press * f_lambda, 0.1)


class PropriedadesGasesCantera:
    """Propriedades termodinamicas via Cantera para integracao NOx."""
    R_UNIVERSAL_KJ = 8.314

    def __init__(self, lambda_ar: float, percentual_biodiesel: float,
                 T_ref: float, P_ref: float):
        if not CANTERA_OK:
            raise RuntimeError("Cantera nao disponivel")
        self.lambda_ar = lambda_ar
        self._inicializar_cantera()
        self._calcular_composicoes(T_ref, P_ref)

    def _inicializar_cantera(self):
        try:
            self.gas = ct.Solution('nDodecane_Reitz.yaml', 'nDodecane_IG')
        except Exception:
            self.gas = ct.Solution('gri30.yaml')

    def _calcular_composicoes(self, T_ref, P_ref):
        self.gas.TPX = T_ref, P_ref, 'O2:0.21, N2:0.79'
        self.Y_ar = self.gas.Y.copy()
        n_O2 = 12.5 * (self.lambda_ar - 1.0)
        n_N2 = 12.5 * self.lambda_ar * 3.76
        n_total = 12.0 + 13.0 + n_O2 + n_N2
        self.fracoes_molares = {
            'CO2': 12.0 / n_total, 'H2O': 13.0 / n_total,
            'O2': n_O2 / n_total, 'N2': n_N2 / n_total,
        }
        comp_str = ', '.join(f"{k}:{v}" for k, v in self.fracoes_molares.items())
        self.gas.TPX = T_ref, P_ref, comp_str
        self.Y_produtos = self.gas.Y.copy()


class ModeloNOx:
    """Zeldovich manual adaptado de Heywood (1988)."""
    A1 = 1.8e13
    EA1 = 319e6
    R_UNIVERSAL_KJ = 8.314

    def __init__(self, props: PropriedadesGasesCantera):
        self.props = props

    def calcular_taxa(self, T: float, P: float) -> float:
        if T < 1800:
            return 0.0
        R_J = self.R_UNIVERSAL_KJ * 1000.0
        x_O2 = self.props.fracoes_molares['O2']
        x_N2 = self.props.fracoes_molares['N2']
        conc_N2 = x_N2 * P / (R_J * T)
        Kp_O_atm = 3.6e3 * np.exp(-31090 / T)
        Kp_O_Pa = Kp_O_atm * 101325.0
        if x_O2 > 0 and P > 0:
            termo = Kp_O_Pa * x_O2 / P
            conc_O = np.sqrt(termo) * P / (R_J * T) if termo > 0 else 0.0
        else:
            conc_O = 0.0
        k1 = self.A1 * np.exp(-self.EA1 / (R_J * T))
        return 2 * k1 * conc_O * conc_N2


def calcular_nox_zeldovich(theta_deg, T_K, P_Pa, lambda_excess, rpm, V_m3,
                           props: PropriedadesGasesCantera) -> float:
    theta_deg = np.asarray(theta_deg)
    T_K = np.asarray(T_K)
    P_Pa = np.asarray(P_Pa)
    V_m3 = np.asarray(V_m3)
    nox_model = ModeloNOx(props)
    m_NO_hist = np.zeros(len(theta_deg))
    omega = rpm * np.pi / 30.0
    M_NO = 30.01
    for i in range(1, len(theta_deg)):
        dtheta_rad = abs(np.radians(theta_deg[i] - theta_deg[i - 1]))
        dt = dtheta_rad / omega if omega > 0 else 0.0
        T = float(T_K[i])
        P = float(P_Pa[i])
        V = float(V_m3[i])
        if dt <= 0 or T < 1500.0:
            m_NO_hist[i] = m_NO_hist[i - 1]
            continue
        rate = nox_model.calcular_taxa(T, P)
        dm_NO = rate * V * dt * M_NO * 1e6
        m_NO_hist[i] = m_NO_hist[i - 1] + dm_NO
    T_exh = T_K[-1]; P_exh = P_Pa[-1]; V_exh = V_m3[-1]
    n_total = P_exh * V_exh / (R_UNIVERSAL * T_exh / 1000)
    if n_total > 0:
        n_NO = m_NO_hist[-1] / (M_NO * 1e6)
        return max((n_NO / n_total) * 1e6, 0.0)
    return 0.0


def estimar_co2_g_per_kWh(blend_percent: float, bsfc_g_per_kWh: float,
                          considerar_biodiesel_neutro: bool = False) -> float:
    co2_diesel = 3.15
    co2_biodiesel = 2.92
    w_bio = blend_percent / 100.0
    w_diesel = 1.0 - w_bio
    if considerar_biodiesel_neutro:
        co2_factor = w_diesel * co2_diesel
    else:
        co2_factor = w_diesel * co2_diesel + w_bio * co2_biodiesel
    return bsfc_g_per_kWh * co2_factor


def estimar_fuligem_relativa(T_max_K: float, lambda_excess: float,
                             blend_percent: float) -> float:
    f_lambda = (1.3 / lambda_excess) ** 2
    f_temp = (T_max_K / 2500.0) ** 1.5
    f_bio = 1.0 - (blend_percent / 100.0) * 0.4
    return max(f_lambda * f_temp * f_bio, 0.0)


# ---------------------------------------------------------------------------
# Simulador principal
# ---------------------------------------------------------------------------
class SimuladorMotorDiesel:

    def __init__(self, motor: ParametrosMotor,
                 combustivel: ParametrosCombustivel,
                 combustao: ParametrosCombustao,
                 verbose: bool = False):
        if not CANTERA_OK:
            raise RuntimeError("Cantera nao disponivel (instale: pip install cantera)")
        self.motor = motor
        self.comb_params = combustivel
        self.combustao = combustao
        self.verbose = verbose
        try:
            self.gas = ct.Solution('nDodecane_Reitz.yaml', 'nDodecane_IG')
            fuel_species_list = ['c12h26', 'C12H26', 'NC12H26', 'n-C12H26']
            self.fuel_name = next(sp for sp in fuel_species_list
                                  if sp in self.gas.species_names)
        except Exception:
            self.gas = ct.Solution('gri30.yaml')
            self.fuel_name = 'CH4'
        self.phi = 1.0 / self.comb_params.lambda_ar
        self.props = PropriedadesGasesCantera(
            self.comb_params.lambda_ar,
            self.comb_params.percentual_biodiesel,
            T_ADM, P_ADM,
        )

    def simular_ciclo(self, d_theta: float = 0.5) -> Dict[str, Any]:
        theta_vetor = np.arange(-180.0, 181.0, d_theta)
        n = len(theta_vetor)
        P = np.zeros(n); T = np.zeros(n); V = np.zeros(n); U = np.zeros(n)
        x_burned = np.zeros(n)
        Q_wall_acum_vetor = np.zeros(n)

        V[0] = calcular_volume(-180.0, self.motor)
        V_c = calcular_volume(0.0, self.motor)
        T[0] = T_ADM; P[0] = P_ADM

        self.gas.set_equivalence_ratio(
            self.phi, f'{self.fuel_name}:1.0', 'O2:0.21, N2:0.79'
        )
        self.gas.TP = T[0], P[0]
        m_total = self.gas.density * V[0]
        Y_fuel = self.gas[self.fuel_name].Y[0]
        m_comb = m_total * Y_fuel
        Q_total = m_comb * self.comb_params.PCI_blend
        U[0] = self.gas.int_energy_mass * m_total

        Q_wall_acum = 0.0
        Q_comb_acum = 0.0
        U_p = self.motor.velocidade_media_pistao
        omega = self.motor.rotacao * np.pi / 30.0

        for i in range(1, n):
            theta = theta_vetor[i]
            dt = np.radians(d_theta) / omega
            V[i] = calcular_volume(theta, self.motor)
            dV = V[i] - V[i - 1]
            x_burned[i] = fracao_queimada_dupla_wiebe(theta, self.combustao)
            dx = x_burned[i] - x_burned[i - 1]
            dQ_comb = dx * Q_total
            Q_comb_acum += dQ_comb
            dW = P[i - 1] * dV

            A_ht = cylinder_area(self.motor.diametro, V[i - 1], V_c)
            is_comb = (dQ_comb / dt) > 1e3 if dt > 0 else False
            h_c = woschni_heat_transfer_coeff(P[i - 1], T[i - 1], U_p,
                                              self.motor.diametro, is_comb)
            dQ_wall = max(h_c * A_ht * (T[i - 1] - T_PAREDE) * dt, 0.0)
            Q_wall_acum += dQ_wall
            Q_wall_acum_vetor[i] = Q_wall_acum

            U[i] = U[i - 1] + dQ_comb - dQ_wall - dW
            u_spec = U[i] / m_total
            v_spec = V[i] / m_total
            try:
                self.gas.UV = u_spec, v_spec
                T[i] = self.gas.T
                P[i] = self.gas.P
            except Exception:
                T[i] = T[i - 1]; P[i] = P[i - 1]; U[i] = U[i - 1]

        W_ciclo = calcular_trabalho_indicado(P, V)
        NOx_ppm = calcular_nox_zeldovich(
            theta_vetor, T, P, self.comb_params.lambda_ar,
            self.motor.rotacao, V, self.props
        )
        return {
            "theta_deg": theta_vetor, "P_Pa": P, "T_K": T, "V_m3": V,
            "m_comb_ciclo_cil": m_comb, "m_total_cil": m_total,
            "Q_total_J": Q_total, "Q_parede_J": Q_wall_acum,
            "W_ciclo_J": W_ciclo, "NOx_ppm_zeldovich": NOx_ppm,
        }

    def analisar_desempenho_e_emissoes(self, d_theta: float = 0.5) -> AnaliseCompleta:
        out = self.simular_ciclo(d_theta)
        P_Pa, T_K, V_m3 = out['P_Pa'], out['T_K'], out['V_m3']
        W_i = out['W_ciclo_J']
        m_fuel = out['m_comb_ciclo_cil']
        V_d = self.motor.volume_deslocado
        LHV = self.comb_params.PCI_blend

        IMEP_Pa = W_i / V_d
        IMEP_bar = IMEP_Pa / 1e5
        rpm_k = self.motor.rotacao / 1000.0
        FMEP_bar = 0.97 + 0.15 * rpm_k + 0.05 * rpm_k ** 2
        BMEP_bar = IMEP_bar - FMEP_bar

        W_atrito = FMEP_bar * 1e5 * V_d
        W_eixo = W_i - W_atrito
        cps = self.motor.rotacao / 120.0  # ciclos/s (4-tempos)
        P_eixo_kW = (W_eixo * cps * self.motor.n_cilindros) / 1000.0
        Torque = (P_eixo_kW * 1000.0) / (self.motor.rotacao * np.pi / 30.0)

        Q_in = m_fuel * LHV
        eta_i = W_i / Q_in if Q_in > 0 else 0.0
        eta_eixo = W_eixo / Q_in if Q_in > 0 else 0.0
        eta_m = W_eixo / W_i if W_i > 0 else 0.0

        m_fuel_g_h = m_fuel * self.motor.n_cilindros * cps * 1000.0 * 3600.0
        BSFC = m_fuel_g_h / P_eixo_kW if P_eixo_kW > 0 else 0.0

        p_max_bar = float(np.max(P_Pa)) / 1e5
        T_max = float(np.max(T_K))
        theta_p_max = float(out['theta_deg'][int(np.argmax(P_Pa))])

        NOx = out['NOx_ppm_zeldovich']
        if NOx is None or NOx <= 0 or math.isnan(NOx):
            NOx = estimar_nox_correlacao(T_max, p_max_bar, self.comb_params.lambda_ar)
        CO2 = estimar_co2_g_per_kWh(self.comb_params.percentual_biodiesel, BSFC)
        Soot = estimar_fuligem_relativa(T_max, self.comb_params.lambda_ar,
                                        self.comb_params.percentual_biodiesel)

        return AnaliseCompleta(
            potencia_kW=P_eixo_kW, torque_Nm=Torque, bsfc_g_kWh=BSFC,
            eficiencia_termica=eta_eixo * 100.0,
            p_max_bar=p_max_bar, T_max_K=T_max, theta_p_max_deg=theta_p_max,
            IMEP_bar=IMEP_bar, BMEP_bar=BMEP_bar, FMEP_bar=FMEP_bar,
            eta_i_percent=eta_i * 100.0, eta_m_percent=eta_m * 100.0,
            Q_total_J=out['Q_total_J'], Q_parede_J=out['Q_parede_J'],
            W_ciclo_J=W_i,
            perda_termica_percent=(out['Q_parede_J'] / out['Q_total_J']) * 100.0,
            NOx_ppm=NOx, CO2_g_kWh=CO2, Soot_index=Soot,
            P_ciclo_Pa=P_Pa, V_ciclo_m3=V_m3,
            Theta_ciclo_deg=out['theta_deg'], T_ciclo_K=T_K,
        )


# ---------------------------------------------------------------------------
# Exergoeconomia do motor — preservada
# ---------------------------------------------------------------------------
@dataclass
class ParametrosExergeticos:
    T0_K: float = 298.15
    P0_Pa: float = 101325.0
    phi_diesel: float = 1.04
    phi_biodiesel: float = 1.06
    T_escape_K: float = 700.0
    cp_escape_J_kgK: float = 1100.0


@dataclass
class ParametrosEconomicos:
    """Precos R$/litro em Abril/2026, Manaus (dossier).

    Os custos sociais (NOx, fuligem) e o preco do diesel duplicavam valores
    de exergoeconomia.ParametrosExergoEconomicos. Mantidos aqui apenas para
    a analise standalone do motor 0D (motor_extensoes); para o sistema
    completo, sempre use ParametrosExergoEconomicos.

    NOTA: para coerencia com o modo Rio Negro (preco_diesel = 11 R$/L),
    chame `from_exergoeconomicos(p_eco)` para sincronizar os valores.
    """
    preco_diesel_R_litro: float = 9.00  # S10 Manaus urbano (default)
    preco_biodiesel_R_litro: float = 7.50
    densidade_diesel_kg_m3: float = 850.0
    densidade_biodiesel_kg_m3: float = 880.0
    custo_social_NOx_R_kg: float = 25.50
    custo_social_Fuligem_R_kg: float = 50.00
    baseline_ef_NOx_g_kWh: float = 10.0
    baseline_ef_Fuligem_g_kWh: float = 1.0

    @classmethod
    def from_exergoeconomicos(cls, p_eco) -> "ParametrosEconomicos":
        """Sincroniza com ParametrosExergoEconomicos (single source of truth).

        Util para garantir que motor_0d use o mesmo preco diesel que o resto
        da pipeline (ex: 11 R$/L em modo_rio_negro).
        """
        return cls(
            preco_diesel_R_litro=p_eco.preco_diesel_R_L,
            custo_social_NOx_R_kg=p_eco.custo_NOx_R_kg,
            custo_social_Fuligem_R_kg=p_eco.custo_fuligem_R_kg,
        )


@dataclass
class AnaliseExergetica:
    blend: int
    Ex_fuel_kW: float
    Ex_produto_kW: float
    Ex_Qparede_kW: float
    Ex_escape_kW: float
    Ex_destruida_kW: float
    eta_exergetica_percent: float


@dataclass
class AnaliseEconomica:
    blend: int
    Custo_fuel_R_h: float
    Custo_destruicao_R_h: float
    Custo_ambiental_NOx_R_h: float
    Custo_ambiental_Fuligem_R_h: float
    Custo_ambiental_Total_R_h: float
    Custo_Operacional_Total_R_h: float


def calcular_analise_exergetica(
    res: AnaliseCompleta,
    comb_params: ParametrosCombustivel,
    ex_params: ParametrosExergeticos,
) -> AnaliseExergetica:
    blend = comb_params.percentual_biodiesel
    f_b = blend / 100.0
    T0 = ex_params.T0_K
    try:
        gas_ex = ct.Solution('nDodecane_Reitz.yaml', 'nDodecane_IG')
        fuel_name = next(s for s in ['c12h26', 'C12H26', 'n-C12H26']
                         if s in gas_ex.species_names)
    except Exception:
        gas_ex = ct.Solution('gri30.yaml')
        fuel_name = 'CH4'
    phi = 1.0 / comb_params.lambda_ar
    gas_ex.set_equivalence_ratio(phi, fuel_name, 'O2:0.21, N2:0.79')
    gas_ex.TP = ex_params.T_escape_K, ex_params.P0_Pa
    gas_ex.equilibrate('TP')
    h_escape = gas_ex.enthalpy_mass
    s_escape = gas_ex.entropy_mass
    gas_ex.TP = T0, ex_params.P0_Pa
    h0 = gas_ex.enthalpy_mass
    s0 = gas_ex.entropy_mass

    Ex_produto = res.potencia_kW
    m_fuel_kg_s = (res.bsfc_g_kWh * res.potencia_kW / 1000.0) / 3600.0
    m_ar_kg_s = m_fuel_kg_s * comb_params.AFR_estequiometrico * comb_params.lambda_ar
    m_esc_kg_s = m_fuel_kg_s + m_ar_kg_s

    pci = comb_params.PCI_blend
    phi_blend = f_b * ex_params.phi_biodiesel + (1 - f_b) * ex_params.phi_diesel
    Ex_fuel = (m_fuel_kg_s * pci * phi_blend) / 1000.0

    Q_total_kW = (m_fuel_kg_s * pci) / 1000.0
    Q_parede_kW = Q_total_kW * (res.perda_termica_percent / 100.0)
    Ex_Qparede = Q_parede_kW * (1.0 - T0 / T_PAREDE)

    a_ph = (h_escape - h0) - T0 * (s_escape - s0)
    Ex_escape = (m_esc_kg_s * a_ph) / 1000.0

    Ex_destruida = max(Ex_fuel - Ex_produto - Ex_Qparede - Ex_escape, 0.0)
    eta_ex = (Ex_produto / Ex_fuel) * 100.0 if Ex_fuel > 0 else 0.0
    return AnaliseExergetica(int(blend), Ex_fuel, Ex_produto, Ex_Qparede,
                             Ex_escape, Ex_destruida, eta_ex)


def calcular_analise_economica(
    res: AnaliseCompleta,
    res_2lei: AnaliseExergetica,
    eco_params: ParametrosEconomicos,
    res_1lei_baseline: AnaliseCompleta,
) -> AnaliseEconomica:
    blend = res_2lei.blend
    f_b = blend / 100.0
    preco_d = eco_params.preco_diesel_R_litro / (eco_params.densidade_diesel_kg_m3 / 1000.0)
    preco_b = eco_params.preco_biodiesel_R_litro / (eco_params.densidade_biodiesel_kg_m3 / 1000.0)
    preco = f_b * preco_b + (1 - f_b) * preco_d

    m_fuel_kg_h = res.bsfc_g_kWh * res.potencia_kW / 1000.0
    C_fuel = m_fuel_kg_h * preco
    frac_d = res_2lei.Ex_destruida_kW / res_2lei.Ex_fuel_kW if res_2lei.Ex_fuel_kW > 1e-9 else 0.0
    C_dest = C_fuel * frac_d

    NOx_base = res_1lei_baseline.NOx_ppm
    rel_NOx = res.NOx_ppm / NOx_base if NOx_base > 1e-9 else 1.0
    ef_NOx = eco_params.baseline_ef_NOx_g_kWh * rel_NOx
    C_NOx = (ef_NOx * res.potencia_kW / 1000.0) * eco_params.custo_social_NOx_R_kg

    Fulig_base = res_1lei_baseline.Soot_index
    rel_F = res.Soot_index / Fulig_base if Fulig_base > 1e-9 else 1.0
    ef_F = eco_params.baseline_ef_Fuligem_g_kWh * rel_F
    C_F = (ef_F * res.potencia_kW / 1000.0) * eco_params.custo_social_Fuligem_R_kg

    C_amb = C_NOx + C_F
    C_op = C_fuel + C_amb
    return AnaliseEconomica(int(blend), C_fuel, C_dest, C_NOx, C_F, C_amb, C_op)


# ---------------------------------------------------------------------------
# Helper de alto nivel para o orquestrador
# ---------------------------------------------------------------------------
def simular_motor_nominal(verbose: bool = False) -> AnaliseCompleta:
    """Executa simulacao do motor MWM D229.6 em condicao nominal (diesel puro)."""
    motor = ParametrosMotor()
    combustivel = ParametrosCombustivel()
    combustao = ParametrosCombustao()
    sim = SimuladorMotorDiesel(motor, combustivel, combustao, verbose=verbose)
    return sim.analisar_desempenho_e_emissoes(d_theta=0.5)


def simular_motor_em_lambda(lambda_ar: float,
                             d_theta: float = 1.0,
                             motor: Optional[ParametrosMotor] = None,
                             combustao: Optional[ParametrosCombustao] = None,
                             ) -> AnaliseCompleta:
    """Simula o motor MWM D229.6 com lambda_ar customizado (carga parcial).

    Em motores diesel, a carga eh controlada pela quantidade de combustivel
    injetado por ciclo, que se traduz em lambda (razao ar-combustivel).
    Lambdas baixos (1.3-1.5) = plena carga; lambdas altos (3.0-4.0) =
    cargas baixas. Esta funcao permite mapear toda a curva de operacao.

    Parameters
    ----------
    lambda_ar : float
        Razao ar/combustivel relativa (lambda = AFR_real / AFR_estequiometrico).
        Valores tipicos: 1.3 plena carga, 4.0 em 20-25% carga.
    d_theta : float, default 1.0
        Passo angular em graus para integracao (1.0 = rapido; 0.5 = preciso).
    motor : ParametrosMotor, optional
        Geometria do motor. Default = MWM D229-6 nominal.
    combustao : ParametrosCombustao, optional
        Parametros Wiebe. Default mantem timing nominal.

    Returns
    -------
    AnaliseCompleta
        Mesma estrutura que simular_motor_nominal, mas no ponto operacional
        especificado.
    """
    motor = motor or ParametrosMotor()
    combustao = combustao or ParametrosCombustao()
    combustivel = ParametrosCombustivel(lambda_ar=lambda_ar)
    sim = SimuladorMotorDiesel(motor, combustivel, combustao)
    return sim.analisar_desempenho_e_emissoes(d_theta=d_theta)


def construir_mapa_bsfc(
    lambdas: Optional[list] = None,
    d_theta: float = 1.0,
    verbose: bool = False,
):
    """Constroi mapa BSFC tabulado varrendo lambdas (carga parcial).

    Para cada lambda, roda 0D completo e extrai BSFC, potencia, eta termica,
    NOx, etc. Retorna DataFrame indexado por load_frac (= P/P_max).

    Util para acoplar 0D dinamicamente ao LP/MILP: em vez da curva U
    fenomenologica (`bsfc(load) = bsfc_nom * (1 + 0.6*(1-load)^2)`), o
    ModeloGeradorDiesel interpola este mapa, capturando a fisica real do
    motor em carga parcial.

    Parameters
    ----------
    lambdas : list of float, optional
        Lambdas a varrer. Default cobre 22-100% de carga em 6 pontos.
    d_theta : float, default 1.0
        Passo angular do 0D (em graus).
    verbose : bool, default False
        Imprime progresso de cada simulacao.

    Returns
    -------
    pandas.DataFrame
        Colunas: lambda_ar, P_kW, load_frac, BSFC_g_kWh, eta_termica_pct,
                 eta_i_pct, NOx_ppm, T_max_K, CO2_g_kWh
        Ordenado por load_frac crescente (do menor para o maior).
    """
    import pandas as pd

    if lambdas is None:
        # 6 pontos cobrindo 22% a 100% de carga
        lambdas = [1.3, 1.5, 2.0, 2.5, 3.0, 4.0]

    linhas = []
    for lam in lambdas:
        if verbose:
            print(f"  Simulando 0D em lambda={lam:.2f}...")
        res = simular_motor_em_lambda(lam, d_theta=d_theta)
        linhas.append({
            "lambda_ar": lam,
            "P_kW": res.potencia_kW,
            "BSFC_g_kWh": res.bsfc_g_kWh,
            "eta_termica_pct": res.eficiencia_termica,
            "eta_i_pct": res.eta_i_percent,
            "NOx_ppm": res.NOx_ppm,
            "T_max_K": res.T_max_K,
            "CO2_g_kWh": res.CO2_g_kWh,
            "IMEP_bar": res.IMEP_bar,
            "BMEP_bar": res.BMEP_bar,
        })

    df = pd.DataFrame(linhas)
    P_max = df["P_kW"].max()
    df["load_frac"] = df["P_kW"] / P_max if P_max > 0 else 0.0
    df = df.sort_values("load_frac").reset_index(drop=True)
    df.attrs["P_max_kW"] = float(P_max)
    df.attrs["lambdas_simulados"] = lambdas
    df.attrs["d_theta"] = d_theta
    return df


def carregar_mapa_bsfc_com_cache(
    cache_path: Optional[str] = None,
    lambdas: Optional[list] = None,
    d_theta: float = 1.0,
    forcar_regenerar: bool = False,
    verbose: bool = False,
):
    """Carrega mapa BSFC do cache (pickle) ou gera + cacheia.

    Em rerruns, o cache evita re-rodar a simulacao 0D (que custa ~0.5-2 s
    por ponto; varredura completa ~5-15 s).

    Parameters
    ----------
    cache_path : str, optional
        Caminho do pickle. Default = outputs/cache/motor_bsfc_map.pkl.
    lambdas, d_theta : ver construir_mapa_bsfc
    forcar_regenerar : bool, default False
        Ignora cache existente e regenera o mapa.
    verbose : bool, default False

    Returns
    -------
    pandas.DataFrame
    """
    import os
    import pandas as pd

    if cache_path is None:
        env_cache = os.environ.get("TCC_CACHE_DIR")
        cache_dir = env_cache if env_cache else "outputs/cache"
        cache_path = os.path.join(cache_dir, "motor_bsfc_map.pkl")

    if not forcar_regenerar and os.path.exists(cache_path):
        try:
            df = pd.read_pickle(cache_path)
            if verbose:
                print(f"  Mapa BSFC carregado do cache: {cache_path}")
            return df
        except Exception:
            pass  # cache corrompido — regenera

    df = construir_mapa_bsfc(lambdas, d_theta, verbose)

    # Salva cache (best-effort)
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df.to_pickle(cache_path)
        if verbose:
            print(f"  Mapa BSFC cacheado em: {cache_path}")
    except Exception:
        pass

    return df


if __name__ == "__main__":
    res = simular_motor_nominal(verbose=True)
    print(f"\nPotencia:      {res.potencia_kW:.2f} kW")
    print(f"BSFC:          {res.bsfc_g_kWh:.1f} g/kWh")
    print(f"Eta termica:   {res.eficiencia_termica:.2f} %")
    print(f"P_max:         {res.p_max_bar:.1f} bar")
    print(f"T_max:         {res.T_max_K:.0f} K")
    print(f"NOx:           {res.NOx_ppm:.1f} ppm")
    print(f"CO2:           {res.CO2_g_kWh:.1f} g/kWh")
