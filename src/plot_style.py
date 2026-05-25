"""
plot_style.py - Estilo visual unico para todas as figuras do TCC.

Centraliza paleta de cores, rcParams do matplotlib e helpers para evitar
divergencias estetic as entre modulos (MC, Sobol, grid, cross-validate, etc.).

Uso tipico no inicio de cada main():
    from plot_style import aplicar_estilo, CORES_CEN, CORES_FONTE
    aplicar_estilo()
    ...
    ax.plot(..., color=CORES_CEN['A'])
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paletas de referencia (ja usadas de forma consistente nos modulos)
# ---------------------------------------------------------------------------
# Cenarios (A = residencia ribeirinha, B = comercio isolado, C = escola rural)
CORES_CEN = {
    "A": "#d62728",   # vermelho
    "B": "#2ca02c",   # verde
    "C": "#1f77b4",   # azul
}

# Fontes de energia (para despacho horario, barras de CAPEX, balancos)
CORES_FONTE = {
    "FV": "#ffb300",       # amarelo sol
    "EOL": "#4dabf7",      # azul ceu
    "BAT": "#748ffc",      # violeta
    "DSL": "#495057",      # chumbo
    "REDE": "#adb5bd",     # cinza claro
    "CARGA": "#212529",    # preto
    "EXCEDENTE": "#d0d0d0",
}

# Sinal (positivo/negativo) para tornado, sensibilidade
CORES_SINAL = {
    "positivo": "#d9534f",  # correlacao positiva (aumenta c_ex)
    "negativo": "#5bc0de",  # correlacao negativa (reduz c_ex)
    "S1": "#1f77b4",        # indice principal Sobol
    "ST": "#ff7f0e",        # indice total Sobol
}


# ---------------------------------------------------------------------------
# rcParams unificados
# ---------------------------------------------------------------------------
_RC = {
    # tipografia
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
    # eixos e grid
    "axes.grid": True,
    "axes.grid.axis": "both",
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    # linhas
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    # figuras
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    # legenda
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "lightgray",
}


def aplicar_estilo() -> None:
    """Aplica rcParams unificados. Chamar no inicio de cada main() de modulo."""
    mpl.rcParams.update(_RC)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def finalizar_figura(fig: plt.Figure, caminho, dpi: int = 150) -> None:
    """Aplica tight_layout, salva com dpi padrao e fecha a figura."""
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(str(caminho), dpi=dpi)
    plt.close(fig)


def moldura_cenario(ax: plt.Axes, cod: str) -> None:
    """Pinta borda esquerda do axis com a cor do cenario (sutil)."""
    for side in ("left",):
        ax.spines[side].set_color(CORES_CEN.get(cod, "black"))
        ax.spines[side].set_linewidth(2.0)


def titulo_cenario(cod: str, subt: str = "") -> str:
    nomes = {"A": "A - residencia ribeirinha",
             "B": "B - comercio isolado",
             "C": "C - escola rural"}
    base = nomes.get(cod, f"Cenario {cod}")
    return f"{base} | {subt}" if subt else base


__all__ = [
    "CORES_CEN", "CORES_FONTE", "CORES_SINAL",
    "aplicar_estilo", "finalizar_figura",
    "moldura_cenario", "titulo_cenario",
]
