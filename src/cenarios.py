"""
cenarios.py — Perfis de carga horarios e restricoes estruturais dos
tres cenarios de flutuantes amazonicos (dossier).

Cenario A — Posto de gasolina com mercadinho
  base 1.0-1.5 kW, pico 3-5 kW entre 9h-16h
  consumo 800-1200 kWh/mes
  area FV ate 70 m2 (~15 kWp)
  hub eolico 30 m
  tarifa B3 comercial

Cenario B — Moradia flutuante
  base 0.15 kW, pico 0.8-1.5 kW entre 18h-22h
  consumo 150-250 kWh/mes
  area FV ate 20 m2 (~4 kWp)
  hub eolico 10 m
  tarifa B1 residencial

Cenario C — Restaurante flutuante
  picos abruptos 11h-15h (refrigeracao, exaustao, bomba)
  consumo 600-950 kWh/mes
  area FV ate 50 m2 (~10 kWp)
  hub eolico 20 m
  tarifa B3 comercial
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_HORAS_ANO = 8760


# ---------------------------------------------------------------------------
# Tarifa Amazonas Energia (ref. Abril 2026)
# ---------------------------------------------------------------------------
# Valores com impostos, estimados para Abr/2026 (dossier + ajuste IPCA)
TARIFA_B1_R_KWH = 1.10   # residencial convencional
TARIFA_B3_R_KWH = 1.00   # comercial baixa tensao (premissa)


# ---------------------------------------------------------------------------
# Cenario base
# ---------------------------------------------------------------------------
@dataclass
class Cenario:
    nome: str
    codigo: str
    carga_kW_horaria: np.ndarray              # 8760 pontos
    area_fv_max_m2: float
    pot_fv_max_kWp: float
    altura_hub_eolico_m: float
    tarifa_R_kWh: float
    descricao: str = ""

    @property
    def consumo_anual_kWh(self) -> float:
        return float(self.carga_kW_horaria.sum())

    @property
    def consumo_mensal_medio_kWh(self) -> float:
        return self.consumo_anual_kWh / 12.0

    @property
    def pico_kW(self) -> float:
        return float(self.carga_kW_horaria.max())

    @property
    def base_kW(self) -> float:
        return float(self.carga_kW_horaria.min())


# ---------------------------------------------------------------------------
# Geradores de perfil de carga
# ---------------------------------------------------------------------------
def _dia_semana(hora_ano: np.ndarray) -> np.ndarray:
    """0=segunda..6=domingo, assumindo 1 Jan e segunda."""
    return (hora_ano // 24) % 7


def _perfil_posto(rng: np.random.Generator) -> np.ndarray:
    """Cenario A: posto com mercadinho. Opera 7 dias, pico diurno 9-16h."""
    carga = np.zeros(N_HORAS_ANO)
    hora_ano = np.arange(N_HORAS_ANO)
    hora_dia = hora_ano % 24
    for h in range(N_HORAS_ANO):
        hd = hora_dia[h]
        if hd < 6:
            base = 1.0  # noite: refrigeracao minima
        elif 6 <= hd < 9:
            base = 1.8
        elif 9 <= hd < 17:
            # pico comercial: bombas + ar-cond + balcao
            base = 3.8 + 0.5 * np.sin((hd - 9) * np.pi / 8)
        elif 17 <= hd < 22:
            base = 2.5
        else:
            base = 1.3
        ruido = rng.normal(1.0, 0.08)
        carga[h] = max(base * ruido, 0.3)
    # Escala para consumo mensal ~1000 kWh => anual 12000 kWh
    alvo_kWh_ano = 12000.0
    carga *= alvo_kWh_ano / carga.sum()
    return carga


def _perfil_moradia(rng: np.random.Generator) -> np.ndarray:
    """Cenario B: moradia. Base baixa, pico noturno 18-22h."""
    carga = np.zeros(N_HORAS_ANO)
    hora_ano = np.arange(N_HORAS_ANO)
    hora_dia = hora_ano % 24
    for h in range(N_HORAS_ANO):
        hd = hora_dia[h]
        if hd < 6:
            base = 0.15  # geladeira + stand-by
        elif 6 <= hd < 9:
            base = 0.35  # cafe, chuveiro
        elif 9 <= hd < 18:
            base = 0.20
        elif 18 <= hd < 22:
            base = 1.20 + 0.2 * np.sin((hd - 18) * np.pi / 4)
        else:
            base = 0.30
        ruido = rng.normal(1.0, 0.10)
        carga[h] = max(base * ruido, 0.08)
    alvo_kWh_ano = 2400.0  # ~200 kWh/mes
    carga *= alvo_kWh_ano / carga.sum()
    return carga


def _perfil_restaurante(rng: np.random.Generator) -> np.ndarray:
    """Cenario C: restaurante. Picos abruptos 11-15h, secundario 18-22h."""
    carga = np.zeros(N_HORAS_ANO)
    hora_ano = np.arange(N_HORAS_ANO)
    hora_dia = hora_ano % 24
    ds = _dia_semana(hora_ano)
    for h in range(N_HORAS_ANO):
        hd = hora_dia[h]
        fim_semana = ds[h] >= 5
        mult = 1.15 if fim_semana else 1.0
        if hd < 7:
            base = 0.8  # refrigeracao noturna
        elif 7 <= hd < 10:
            base = 1.5  # preparo
        elif 10 <= hd < 11:
            base = 2.8
        elif 11 <= hd < 15:
            # pico almoco
            base = 5.5 + 0.8 * np.sin((hd - 11) * np.pi / 4)
        elif 15 <= hd < 18:
            base = 1.8
        elif 18 <= hd < 22:
            base = 3.2 + 0.4 * np.sin((hd - 18) * np.pi / 4)
        else:
            base = 1.0
        ruido = rng.normal(1.0, 0.12)
        carga[h] = max(base * mult * ruido, 0.3)
    alvo_kWh_ano = 9000.0  # ~750 kWh/mes
    carga *= alvo_kWh_ano / carga.sum()
    return carga


# ---------------------------------------------------------------------------
# Fabrica dos cenarios
# ---------------------------------------------------------------------------
def construir_cenarios(seed: int = 123) -> dict[str, Cenario]:
    rng = np.random.default_rng(seed)
    cenario_a = Cenario(
        nome="Posto com mercadinho",
        codigo="A",
        carga_kW_horaria=_perfil_posto(rng),
        area_fv_max_m2=70.0,
        pot_fv_max_kWp=15.0,
        altura_hub_eolico_m=30.0,
        tarifa_R_kWh=TARIFA_B3_R_KWH,
        descricao="Flutuante com bombas, refrigeracao e AC. Tarifa B3 comercial.",
    )
    cenario_b = Cenario(
        nome="Moradia flutuante",
        codigo="B",
        carga_kW_horaria=_perfil_moradia(rng),
        area_fv_max_m2=20.0,
        pot_fv_max_kWp=4.0,
        altura_hub_eolico_m=10.0,
        tarifa_R_kWh=TARIFA_B1_R_KWH,
        descricao="Residencia ribeirinha. Restricao severa de peso/area.",
    )
    cenario_c = Cenario(
        nome="Restaurante flutuante",
        codigo="C",
        carga_kW_horaria=_perfil_restaurante(rng),
        area_fv_max_m2=50.0,
        pot_fv_max_kWp=10.0,
        altura_hub_eolico_m=20.0,
        tarifa_R_kWh=TARIFA_B3_R_KWH,
        descricao="Picos de carga em horarios de refeicao. Tarifa B3.",
    )
    return {"A": cenario_a, "B": cenario_b, "C": cenario_c}


if __name__ == "__main__":
    cenarios = construir_cenarios()
    for cod, c in cenarios.items():
        print(f"\n=== Cenario {cod} — {c.nome} ===")
        print(f"  Consumo anual:     {c.consumo_anual_kWh:,.0f} kWh")
        print(f"  Mensal medio:      {c.consumo_mensal_medio_kWh:,.0f} kWh")
        print(f"  Pico:              {c.pico_kW:.2f} kW")
        print(f"  Base:              {c.base_kW:.2f} kW")
        print(f"  Area FV max:       {c.area_fv_max_m2:.0f} m2 / {c.pot_fv_max_kWp:.1f} kWp")
        print(f"  Altura hub eolico: {c.altura_hub_eolico_m:.0f} m")
        print(f"  Tarifa:            R$ {c.tarifa_R_kWh:.2f}/kWh")
