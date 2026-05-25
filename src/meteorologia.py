"""
meteorologia.py — Sintetiza serie horaria (TMY) para Manaus a partir das
medias mensais do dossier (CRESESB, INMET, LBA/INPA).

Fontes:
  Irradiancia (GHI):
      min 4.3 kWh/m2/dia (dez-mar), max 5.5 (ago-out), media anual ~4.75
      Kt entre 0.40 e 0.55 (alta difusa)
  Temperatura:
      min 24 C, max 32.3 C, media 27 C
  Vento (10 m sobre o rio):
      media 2.8-3.5 m/s, Weibull k=1.9, c=3.8
      predominante L, maior fetch no Rio Negro

Gera DataFrame com 8760 pontos indexados por hora do ano (TMY sintetico).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constantes de Manaus
# ---------------------------------------------------------------------------
LAT_MANAUS = -3.10  # graus
LON_MANAUS = -60.02
ALT_MANAUS = 92.0   # m
TZ_MANAUS = -4     # UTC-4 (horario do Amazonas)

# GHI diaria media por mes (kWh/m2/dia), dossier CRESESB-CEPEL
GHI_MENSAL_KWH_M2_DIA = np.array([
    4.30,  # Jan
    4.40,  # Fev
    4.35,  # Mar
    4.60,  # Abr
    4.90,  # Mai
    5.20,  # Jun
    5.40,  # Jul
    5.50,  # Ago
    5.50,  # Set
    5.45,  # Out
    5.10,  # Nov
    4.45,  # Dez
])

# Temperatura media mensal (C) — media entre min/max do dossier
T_MENSAL_C = np.array([
    26.8, 26.7, 26.8, 26.9, 27.2, 27.3,
    27.5, 28.1, 28.3, 28.4, 28.0, 27.3,
])
T_AMPLITUDE_DIURNA_C = 6.5  # amplitude tipica dia/noite

# Vento medio mensal a 10 m (m/s) — pouca sazonalidade
V_VENTO_10M_MEDIO_MS = 3.15
WEIBULL_K = 1.9
WEIBULL_C = 3.8

# Dias por mes (ano nao-bissexto)
DIAS_POR_MES = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
N_HORAS_ANO = 8760


# ---------------------------------------------------------------------------
# Funcoes solares
# ---------------------------------------------------------------------------
def _declinacao_solar(dia_do_ano: np.ndarray) -> np.ndarray:
    """Declinacao solar em graus (formula de Cooper)."""
    return 23.45 * np.sin(np.radians(360.0 * (284.0 + dia_do_ano) / 365.0))


def _angulo_horario(hora_solar: np.ndarray) -> np.ndarray:
    """Angulo horario em graus (15 graus por hora)."""
    return 15.0 * (hora_solar - 12.0)


def _cos_zenital(lat_deg: float, dec_deg: np.ndarray, omega_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    dec = np.radians(dec_deg)
    w = np.radians(omega_deg)
    cosz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(w)
    return np.clip(cosz, 0.0, 1.0)


def _irradiancia_extraterrestre_horaria(dia_do_ano, hora_solar, lat=LAT_MANAUS) -> np.ndarray:
    """G0 horaria (W/m2). Modelo Duffie & Beckman."""
    Gsc = 1367.0  # W/m2
    dec = _declinacao_solar(dia_do_ano)
    omega = _angulo_horario(hora_solar)
    cosz = _cos_zenital(lat, dec, omega)
    E0 = 1.0 + 0.033 * np.cos(np.radians(360.0 * dia_do_ano / 365.0))
    return Gsc * E0 * cosz


# ---------------------------------------------------------------------------
# Geracao do TMY sintetico
# ---------------------------------------------------------------------------
@dataclass
class SerieMeteorologica:
    df: pd.DataFrame  # colunas: GHI_W_m2, T_amb_C, v_vento_10m_ms, hora, dia_ano, mes


def _hora_do_dia_a_mes(hora_ano: np.ndarray) -> np.ndarray:
    """Retorna o mes (1-12) para cada hora do ano."""
    dias_cum = np.cumsum(DIAS_POR_MES)
    horas_cum = dias_cum * 24
    mes = np.searchsorted(horas_cum, hora_ano, side='right') + 1
    return np.clip(mes, 1, 12)


def _cache_path_tmy(seed: int) -> Optional[str]:
    """Retorna caminho do cache TMY (pickle). None se cache desabilitado."""
    import os
    cache_dir = os.environ.get("TCC_CACHE_DIR", "")
    if not cache_dir:
        # Default: outputs/cache/ junto ao projeto
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache_dir = os.path.join(here, "outputs", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"tmy_manaus_seed{seed}.pkl")


def gerar_tmy_manaus(seed: int = 42, use_cache: bool = True) -> pd.DataFrame:
    """Sintetiza TMY horario para Manaus.

    Com use_cache=True, salva/le pickle do TMY (acelera re-runs ~10x).
    Cache em outputs/cache/ (sobrescrevivel via env TCC_CACHE_DIR).
    """
    if use_cache:
        import os
        cache = _cache_path_tmy(seed)
        if cache and os.path.exists(cache):
            try:
                return pd.read_pickle(cache)
            except Exception:
                pass  # cache corrompido — regenera

    rng = np.random.default_rng(seed)

    hora_ano = np.arange(N_HORAS_ANO)
    dia_ano = (hora_ano // 24) + 1
    hora_dia = hora_ano % 24
    mes = _hora_do_dia_a_mes(hora_ano)

    # --- Irradiancia ---
    G0 = _irradiancia_extraterrestre_horaria(dia_ano, hora_dia.astype(float))
    # Alvo diario (W/m2 medio de 24 h) a partir da GHI mensal
    ghi_dia_alvo = GHI_MENSAL_KWH_M2_DIA[mes - 1] * 1000.0  # Wh/m2/dia

    # Integral diaria de G0 (por dia)
    G0_reshape = G0.reshape(365, 24)
    G0_integral_dia = G0_reshape.sum(axis=1)
    # Kt diario variavel (nebulosidade) — beta em torno de media do dossier
    # Kt medio: ghi_alvo / G0_integral
    Kt_medio_dia = ghi_dia_alvo.reshape(365, 24).mean(axis=1) / np.clip(G0_integral_dia, 1, None)
    # Variacao diaria de Kt (beta(a,b))
    Kt_noise = rng.beta(4.0, 4.0, size=365) * 0.3 + 0.85
    Kt_dia = Kt_medio_dia * Kt_noise
    Kt_dia = np.clip(Kt_dia, 0.30, 0.65)
    Kt_horario = np.repeat(Kt_dia, 24)
    GHI = G0 * Kt_horario
    # Adiciona ruido horario (passagens de nuvens)
    ruido = rng.normal(1.0, 0.10, size=N_HORAS_ANO)
    GHI = np.clip(GHI * ruido, 0.0, None)
    GHI[G0 <= 0] = 0.0

    # --- Temperatura ---
    T_mes = T_MENSAL_C[mes - 1]
    # Pico as 14h, minimo as 5h
    fase = np.cos(2 * np.pi * (hora_dia - 14.0) / 24.0)
    T_amb = T_mes + (T_AMPLITUDE_DIURNA_C / 2.0) * fase
    T_amb += rng.normal(0.0, 0.6, size=N_HORAS_ANO)

    # --- Vento a 10 m — amostra Weibull ---
    v10 = rng.weibull(WEIBULL_K, size=N_HORAS_ANO) * WEIBULL_C
    # Leve suavizacao (passeio aleatorio) para evitar ruido puramente branco
    alfa = 0.6
    v_smooth = np.zeros_like(v10)
    v_smooth[0] = v10[0]
    for i in range(1, N_HORAS_ANO):
        v_smooth[i] = alfa * v_smooth[i - 1] + (1 - alfa) * v10[i]
    v10 = v_smooth
    # Calibra para media do dossier
    v10 *= V_VENTO_10M_MEDIO_MS / np.mean(v10)

    # --- Velocidade do Rio Negro (m/s) ---
    # Importado tardio para evitar dependencia circular em testes
    from fontes_renovaveis import gerar_perfil_velocidade_rio_horario
    v_rio = gerar_perfil_velocidade_rio_horario(seed=seed, n_horas=N_HORAS_ANO)

    df = pd.DataFrame({
        "hora_ano": hora_ano,
        "dia_ano": dia_ano,
        "hora_dia": hora_dia,
        "mes": mes,
        "GHI_W_m2": GHI,
        "T_amb_C": T_amb,
        "v_vento_10m_ms": v10,
        "v_rio_ms": v_rio,
    })

    # Salva cache (best-effort — falhas silenciosas para nao quebrar pipeline)
    if use_cache:
        try:
            cache = _cache_path_tmy(seed)
            if cache:
                df.to_pickle(cache)
        except Exception:
            pass

    return df


def extrapolar_vento_altura(v10_ms: np.ndarray, altura_hub_m: float,
                            alpha: float = 0.14) -> np.ndarray:
    """Perfil de potencia: v(h) = v10 * (h/10)**alpha.
    alpha=0.14 tipico sobre agua (rio), 0.2-0.25 sobre terreno rugoso.
    """
    return v10_ms * (altura_hub_m / 10.0) ** alpha


def salvar_tmy_csv(df: pd.DataFrame, caminho: str) -> None:
    df.to_csv(caminho, index=False)


if __name__ == "__main__":
    df = gerar_tmy_manaus()
    print(df.head())
    print("\n--- Validacao ---")
    print(f"GHI media anual:      {df['GHI_W_m2'].mean():.1f} W/m2")
    print(f"GHI soma anual:       {df['GHI_W_m2'].sum()/1000.0:.0f} kWh/m2/ano "
          f"(esperado ~1760)")
    print(f"T_amb media:          {df['T_amb_C'].mean():.2f} C (esperado ~27)")
    print(f"v_vento media (10m):  {df['v_vento_10m_ms'].mean():.2f} m/s "
          f"(esperado ~3.15)")
    print(f"v_vento (30m):        {extrapolar_vento_altura(df['v_vento_10m_ms'].values, 30).mean():.2f} m/s")
