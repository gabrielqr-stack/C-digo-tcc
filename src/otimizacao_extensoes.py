"""
otimizacao_extensoes.py — Analises avancadas do MILP sazonal com
hidrocinetica (Capitulo 3 do TCC).

Contem 10 estudos complementares ao MILP de otimizacao.py:

  1. PRECOS DUAIS (shadow prices): valor marginal de cada classe de
     restricao, extraido da RELAXACAO LP do MILP via res.ineqlin.marginals.
     Os duais sazonais sao agregados (sum) para uma figura legivel.

  2. SENSIBILIDADE PARAMETRICA DETERMINISTICA: varia 1 parametro por vez
     (preco diesel, CAPEX FV, CAPEX BAT, taxa desconto) e gera curvas de
     (FV*, BAT*, HID*, c_ex*).

  3. ANALISE DE BREAK-EVEN: preco de diesel e CAPEX de bateria onde
     Diesel-puro empata com FV+BAT (+HID quando habilitado).

  4. DIAGRAMA do PROBLEMA: figura conceitual do MILP — 17 variaveis,
     15 restricoes, sazonalidade umida/seca, hidrocinetica.

  5. RESTRICOES ATIVAS: heatmap mostrando quais restricoes estao no
     limite (slack ~ 0) no otimo de cada cenario.

  6-10. Sweeps de share renovavel, invariancia da ordem, escala,
        heatmap 2D e analise de orcamento limitado — todos migrados
        para a estrutura MILP (17 vars + hidrocinetica).

Saidas: ~12 figuras + ~8 CSVs em outputs/.

Implementacao: o MILP tem y_dsl binario. Para analises auxiliares
(duais, sweeps, heatmaps) usa-se a RELAXACAO LP — y_dsl tratado como
continuo em [0,1] — o que e suficiente para os insights qualitativos
e permite linprog (mais rapido e com duais).
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from cenarios import Cenario
from exergoeconomia import ParametrosExergoEconomicos
from otimizacao import (
    ALPHA_INCERTEZA_DEFAULT, IDX_MILP, N_VAR_MILP, SEASON_NAMES,
    _computar_coeficientes, _construir_milp,
)


# ---------------------------------------------------------------------------
# Helpers internos — relaxacao LP do MILP + agregacao sazonal
# ---------------------------------------------------------------------------
def _construir_lp_relaxado(coef, p_eco, horizonte_anos,
                           co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
                           permitir_eolica: bool = False,
                           permitir_hidrocinetica: bool = True,
                           escalacao_diesel_aa: float = 0.02,
                           alpha_incerteza: float = ALPHA_INCERTEZA_DEFAULT):
    """Relaxacao LP do MILP sazonal (y_dsl continuo em [0,1]) com bounds
    em formato linprog (lista de tuplas).

    Usado por todas as extensoes — preserva duais (shadow prices) e
    estrutura sazonal + hidrocinetica do MILP original.

    Por default herda ALPHA_INCERTEZA_DEFAULT (0.125) - as analises de
    sensibilidade refletem o backup mandatorio do motor. Use 0.0 para
    fronteira teorica sem backup.
    """
    c, A_ub, b_ub, lb, ub, anuidade_fixa = _construir_milp(
        coef, p_eco, horizonte_anos,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
        permitir_eolica=permitir_eolica,
        escalacao_diesel_aa=escalacao_diesel_aa,
        alpha_incerteza=alpha_incerteza)
    if not permitir_hidrocinetica:
        ub = ub.copy()
        ub[IDX_MILP["x_HID"]] = 0.0
        for s in SEASON_NAMES:
            ub[IDX_MILP[f"E_hid_{s}"]] = 0.0
    bounds = [(float(lb[i]),
               float(ub[i]) if not np.isinf(ub[i]) else None)
              for i in range(N_VAR_MILP)]
    return c, A_ub, b_ub, bounds, anuidade_fixa


def _agregar_solucao(x: np.ndarray) -> Dict[str, float]:
    """Soma fluxos sazonais (umida + seca) em fluxos anuais."""
    out = {
        "x_FV":  float(x[IDX_MILP["x_FV"]]),
        "x_BAT": float(x[IDX_MILP["x_BAT"]]),
        "x_EOL": float(x[IDX_MILP["x_EOL"]]),
        "x_HID": float(x[IDX_MILP["x_HID"]]),
        "y_dsl": float(x[IDX_MILP["y_dsl"]]),
    }
    for fluxo in ("E_fv_dir", "E_fv_bat", "E_eol", "E_hid", "E_bat_s", "E_dsl"):
        out[fluxo] = sum(float(x[IDX_MILP[f"{fluxo}_{s}"]])
                         for s in SEASON_NAMES)
    return out


# ===========================================================================
# 1. PRECOS DUAIS (SHADOW PRICES) — agregados por classe de restricao
# ===========================================================================
# Estrutura do MILP (15 restricoes):
#   Por estacao (s in [umida, seca]): R1_s, R2_s, R3_s, R3hid_s, R4_s, R6_s
#   Anual: R5 (ciclos), R7 (Big-M dsl), R8 (carga min dsl)
#
# Para legibilidade, os duais sazonais sao agregados (soma) por classe.
# Isso da o valor marginal total de relaxar a classe em 1 unidade no ano.
NOMES_RESTRICOES = {
    0: ("R1", "Limite geracao FV"),
    1: ("R2", "Maximo FV diurno"),
    2: ("R3", "Limite geracao eolica"),
    3: ("R3hid", "Limite geracao hidrocinetica"),
    4: ("R4", "Round-trip da bateria"),
    5: ("R6", "Balanco energetico"),
    6: ("R5", "Ciclos x DoD bateria"),
    7: ("R7", "Big-M acoplamento diesel"),
    8: ("R8", "Carga minima diesel"),
    9: ("R9", "Indice de incerteza (backup mandatorio)"),
}

UNIDADE_DUAL = {
    0: "R$/kWh_FV",
    1: "R$/kWh_FV_diurno",
    2: "R$/kWh_EOL",
    3: "R$/kWh_HID",
    4: "R$/kWh_BAT",
    5: "R$/kWh_demanda",
    6: "R$/kWh_BAT_capacidade",
    7: "R$/kWh_diesel",
    8: "R$/kWh_diesel",
    9: "R$/kWh_diesel",
}

# Indices das restricoes por classe na matriz A_ub gerada por _construir_milp.
# Ordem de adicao em _construir_milp: para cada estacao em SEASON_NAMES
# adiciona-se [R1, R2, R3, R3hid, R4, R6]; depois R5_anual, R7, R8.
# Logo, para 2 estacoes (umida=0, seca=1):
#   umida: [0..5], seca: [6..11], anuais: [12, 13, 14]
INDICES_RESTRICOES_POR_CLASSE = {
    0: [0, 6],   # R1
    1: [1, 7],   # R2
    2: [2, 8],   # R3
    3: [3, 9],   # R3hid
    4: [4, 10],  # R4
    5: [5, 11],  # R6
    6: [12],     # R5 anual
    7: [13],     # R7
    8: [14],     # R8
    9: [15],     # R9 (so existe quando alpha_incerteza > 0)
}
N_RESTR_MILP = 15  # 6 por estacao x 2 + R5 + R7 + R8 (sem R9)
N_RESTR_MILP_COM_R9 = 16  # idem + R9 (backup mandatorio)


def extrair_precos_duais(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    verbose: bool = True,
) -> pd.DataFrame:
    """Roda a relaxacao LP do MILP de cada cenario e extrai os precos duais
    (shadow prices) das 9 CLASSES de restricao via res.ineqlin.marginals.

    Os duais sazonais (R1..R6) sao agregados por SOMA das duas estacoes
    (umida + seca), produzindo o valor marginal anual total de relaxar
    cada classe. As restricoes anuais (R5, R7, R8) sao reportadas direto.

    A coluna 'ativa' marca restricao com slack ~ 0 em pelo menos uma das
    estacoes (para R1-R6) ou em si mesma (anuais).

    Saidas:
      outputs/figuras/fig_precos_duais.png  — barras agrupadas por cenario
      outputs/tabelas/precos_duais.csv      — tabela agregada (9 classes)
      outputs/tabelas/restricoes_ativas.csv — slacks por restricao (15 linhas/cen)
    """
    if verbose:
        print("  [duais] extraindo precos sombra "
              "(9 classes agregadas, 15 restricoes brutas)...")

    rows_duais: List[Dict] = []
    rows_slack: List[Dict] = []

    for cod_cen, cen in cenarios.items():
        coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv)
        c, A_ub, b_ub, bounds, _ = _construir_lp_relaxado(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica=False, permitir_hidrocinetica=True)
        res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            print(f"    cenario {cod_cen}: LP falhou ({res.message})")
            continue

        # Duais (HiGHS retorna em res.ineqlin.marginals).
        # Sinal: para min com A_ub @ x <= b_ub, marginais sao <= 0.
        # Tomamos o valor absoluto (interpretacao: economia ao relaxar
        # em 1 unidade o lado direito da restricao).
        duais = np.abs(res.ineqlin.marginals)
        slacks = b_ub - A_ub @ res.x

        # Slack bruto por restricao - adapta ao numero real de restricoes
        # (15 sem R9 ou 16 com R9 quando alpha_incerteza > 0)
        n_restr_real = int(A_ub.shape[0])
        for i in range(n_restr_real):
            ativa_i = bool(abs(slacks[i]) < 1e-3 * max(1.0, abs(b_ub[i]) + 1.0))
            rows_slack.append({
                "cenario": cod_cen,
                "indice_restricao": i,
                "slack": float(slacks[i]),
                "b_ub": float(b_ub[i]),
                "dual_R_por_unidade": float(duais[i]),
                "ativa": ativa_i,
            })

        # Agregacao por classe (soma dos duais sazonais)
        # Filtra classes cujos indices nao existem no MILP atual
        # (ex.: R9 so existe quando alpha_incerteza > 0)
        for classe_id, indices in INDICES_RESTRICOES_POR_CLASSE.items():
            indices_validos = [i for i in indices if i < n_restr_real]
            if not indices_validos:
                continue
            cod, nome = NOMES_RESTRICOES[classe_id]
            dual_total = float(sum(duais[i] for i in indices_validos))
            ativa = any(
                abs(slacks[i]) < 1e-3 * max(1.0, abs(b_ub[i]) + 1.0)
                for i in indices_validos)
            rows_duais.append({
                "cenario": cod_cen,
                "restricao": cod,
                "descricao": nome,
                "dual_R_por_unidade": dual_total,
                "unidade": UNIDADE_DUAL[classe_id],
                "ativa": ativa,
            })

    df_duais = pd.DataFrame(rows_duais)
    df_slack = pd.DataFrame(rows_slack)

    # CSVs
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_duais.to_csv(out_dir / "precos_duais.csv", index=False)
    df_slack.to_csv(out_dir / "restricoes_ativas.csv", index=False)

    # === Figura: barras agrupadas (3 cenarios x 9 classes de restricao) ===
    cenarios_lst = sorted(df_duais["cenario"].unique())
    # Ordem dos rotulos = ordem de NOMES_RESTRICOES (R1, R2, R3, R3hid, R4, R6, R5, R7, R8)
    restricoes_lst = [NOMES_RESTRICOES[i][0]
                      for i in range(len(NOMES_RESTRICOES))]

    fig, ax = plt.subplots(figsize=(14, 6))
    largura = 0.25
    x_pos = np.arange(len(restricoes_lst))
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}

    for i, cen in enumerate(cenarios_lst):
        offset = (i - 1) * largura
        sub = df_duais[df_duais["cenario"] == cen].set_index("restricao")
        valores = [sub.loc[r, "dual_R_por_unidade"] if r in sub.index else 0
                   for r in restricoes_lst]
        ativas = [sub.loc[r, "ativa"] if r in sub.index else False
                  for r in restricoes_lst]
        bars = ax.bar(x_pos + offset, valores, largura,
                      label=f"Cenario {cen}",
                      color=cores_cen.get(cen, "#888888"),
                      edgecolor="black", linewidth=0.6)
        # Marca as ativas com hatch
        for bar, ativa in zip(bars, ativas):
            if ativa and bar.get_height() > 1e-6:
                bar.set_hatch("//")

        # Valores em cima das barras
        for j, v in enumerate(valores):
            if v > 1e-4:
                ax.text(x_pos[j] + offset, v * 1.02, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7, rotation=0)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{r}\n{NOMES_RESTRICOES[i][1][:18]}"
                        for i, r in enumerate(restricoes_lst)],
                       fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Preco dual agregado (R$ / unidade da restricao)")
    ax.set_title("Precos duais (shadow prices) — 9 classes do MILP sazonal\n"
                 "duais sazonais agregados (umida+seca); hatch (//) = "
                 "restricao ATIVA no otimo de alguma estacao",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()

    fig_path = Path(base_dir) / "outputs/figuras/fig_precos_duais.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [duais] OK -> {fig_path.name}")
        # Resumo das restricoes ATIVAS
        for cod_cen in cenarios_lst:
            ativas = df_duais[(df_duais["cenario"] == cod_cen) &
                              (df_duais["ativa"])]["restricao"].tolist()
            print(f"    Cenario {cod_cen}: ativas = {ativas}")

    return df_duais


# ===========================================================================
# 2. SENSIBILIDADE PARAMETRICA DETERMINISTICA
# ===========================================================================
def _otimizar_com_eco_modificado(
    cen: Cenario, meteo: pd.DataFrame, p_eco_mod: ParametrosExergoEconomicos,
    horizonte_anos: int, bsfc_g_kWh: float,
    co2_g_kWh: float, nox_g_kWh: float, fuligem_g_kWh: float,
    bonus_PR_fv: float,
    permitir_hidrocinetica: bool = True,
) -> Dict[str, float]:
    """Helper: roda relaxacao LP do MILP com p_eco modificado.

    Retorna dimensionamento agregado + c_ex (FV, BAT, EOL, HID).
    """
    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                   bonus_PR_fv=bonus_PR_fv)
    c, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
        coef, p_eco_mod, horizonte_anos,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
        permitir_eolica=False,
        permitir_hidrocinetica=permitir_hidrocinetica)
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return {"x_FV": np.nan, "x_BAT": np.nan, "x_HID": np.nan,
                "c_ex": np.nan, "custo_anual": np.nan}
    sol = _agregar_solucao(res.x)
    custo_total = float(res.fun + anuidade_fixa)
    return {
        "x_FV": sol["x_FV"],
        "x_BAT": sol["x_BAT"],
        "x_HID": sol["x_HID"],
        "c_ex": custo_total / coef.E_carga_kWh if coef.E_carga_kWh > 0 else 0,
        "custo_anual": custo_total,
    }


def sensibilidade_parametrica_lp(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco_base: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    n_pontos: int = 11,
    verbose: bool = True,
) -> pd.DataFrame:
    """Varia 4 parametros economicos um por vez e gera curvas
    (FV*, BAT*, c_ex*) por cenario.

    Parametros varridos:
      - preco_diesel_R_L: 6 a 18 R$/L
      - capex_fv_R_Wp: 3 a 7 R$/Wp
      - capex_bateria_R_kWh: 1000 a 2500 R$/kWh
      - taxa_desconto_real: 0.04 a 0.12

    Saidas:
      outputs/figuras/fig_sensibilidade_param_diesel.png
      outputs/figuras/fig_sensibilidade_param_capex_fv.png
      outputs/figuras/fig_sensibilidade_param_capex_bat.png
      outputs/figuras/fig_sensibilidade_param_taxa_desconto.png
      outputs/tabelas/sensibilidade_parametrica_lp.csv
    """
    if verbose:
        print(f"  [sens-param] varrendo 4 parametros x {n_pontos} pontos x "
              f"{len(cenarios)} cenarios = "
              f"{4 * n_pontos * len(cenarios)} otimizacoes...")

    parametros = {
        "preco_diesel_R_L": (6.0, 18.0, "Preco diesel (R$/L)", 11.0),
        "capex_fv_R_Wp": (3.0, 7.0, "CAPEX FV (R$/Wp)",
                          p_eco_base.capex_fv_R_Wp),
        "capex_bateria_R_kWh": (1000.0, 2500.0, "CAPEX BAT (R$/kWh)",
                                 p_eco_base.capex_bateria_R_kWh),
        "taxa_desconto_real": (0.04, 0.12, "Taxa desconto real (-)",
                                p_eco_base.taxa_desconto_real),
    }

    todas_linhas: List[Dict] = []
    for nome_p, (vmin, vmax, label, vbase) in parametros.items():
        valores = np.linspace(vmin, vmax, n_pontos)
        for v in valores:
            for cod_cen, cen in cenarios.items():
                p_eco_mod = deepcopy(p_eco_base)
                setattr(p_eco_mod, nome_p, float(v))
                out = _otimizar_com_eco_modificado(
                    cen, meteo, p_eco_mod, horizonte_anos, bsfc_g_kWh,
                    co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv)
                todas_linhas.append({
                    "parametro": nome_p, "valor_param": float(v),
                    "valor_baseline": vbase,
                    "cenario": cod_cen,
                    **out,
                })
        if verbose:
            print(f"    {nome_p} ok ({n_pontos} pontos x {len(cenarios)} cen)")

    df = pd.DataFrame(todas_linhas)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sensibilidade_parametrica_lp.csv", index=False)

    # === Figuras: 1 por parametro com 3 paineis (FV*, BAT*, c_ex*) ===
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}
    nome_arq = {"preco_diesel_R_L": "diesel",
                "capex_fv_R_Wp": "capex_fv",
                "capex_bateria_R_kWh": "capex_bat",
                "taxa_desconto_real": "taxa_desconto"}

    for nome_p, (vmin, vmax, label, vbase) in parametros.items():
        sub = df[df["parametro"] == nome_p]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        for cen, cor in cores_cen.items():
            cs = sub[sub["cenario"] == cen]
            axes[0].plot(cs["valor_param"], cs["x_FV"], "o-",
                         color=cor, label=f"Cenario {cen}", markersize=5)
            axes[1].plot(cs["valor_param"], cs["x_BAT"], "o-",
                         color=cor, label=f"Cenario {cen}", markersize=5)
            axes[2].plot(cs["valor_param"], cs["c_ex"], "o-",
                         color=cor, label=f"Cenario {cen}", markersize=5)

        for ax, ylab, titulo in zip(
            axes,
            ["FV* (kWp)", "BAT* (kWh)", "c_ex* (R$/kWh_ex)"],
            [f"FV otimo vs {label}",
             f"BAT otimo vs {label}",
             f"c_ex otimo vs {label}"],
        ):
            ax.axvline(vbase, color="gray", ls="--", alpha=0.5,
                       label=f"baseline = {vbase:.2f}")
            ax.set_xlabel(label)
            ax.set_ylabel(ylab)
            ax.set_title(titulo, fontsize=10, fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")

        fig.suptitle(f"Sensibilidade parametrica deterministica — {label}",
                     fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])

        fig_path = (Path(base_dir) /
                    f"outputs/figuras/fig_sensibilidade_param_{nome_arq[nome_p]}.png")
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    if verbose:
        print("  [sens-param] OK -> 4 figuras geradas")
    return df


# ===========================================================================
# 3. ANALISE DE BREAK-EVEN
# ===========================================================================
def _custo_diesel_puro(
    cen: Cenario, meteo: pd.DataFrame, p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int, bsfc_g_kWh: float,
    co2_g_kWh: float, nox_g_kWh: float, fuligem_g_kWh: float,
    bonus_PR_fv: float,
) -> float:
    """Custo anualizado de operar 100% com diesel (configuracao C1).

    Zera todas as capacidades renovaveis (FV, BAT, EOL, HID) e fixa
    y_dsl=1 (diesel obrigatorio), forcando E_dsl >= E_carga.
    """
    coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                   bonus_PR_fv=bonus_PR_fv)
    c, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
        coef, p_eco, horizonte_anos,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
        permitir_eolica=False, permitir_hidrocinetica=False)
    # Zera capacidades renovaveis + fluxos renovaveis
    bounds_diesel = list(bounds)
    bounds_diesel[IDX_MILP["x_FV"]] = (0.0, 0.0)
    bounds_diesel[IDX_MILP["x_BAT"]] = (0.0, 0.0)
    bounds_diesel[IDX_MILP["x_EOL"]] = (0.0, 0.0)
    bounds_diesel[IDX_MILP["x_HID"]] = (0.0, 0.0)
    bounds_diesel[IDX_MILP["y_dsl"]] = (1.0, 1.0)  # diesel obrigatorio
    for s in SEASON_NAMES:
        bounds_diesel[IDX_MILP[f"E_fv_dir_{s}"]] = (0.0, 0.0)
        bounds_diesel[IDX_MILP[f"E_fv_bat_{s}"]] = (0.0, 0.0)
        bounds_diesel[IDX_MILP[f"E_eol_{s}"]] = (0.0, 0.0)
        bounds_diesel[IDX_MILP[f"E_hid_{s}"]] = (0.0, 0.0)
        bounds_diesel[IDX_MILP[f"E_bat_s_{s}"]] = (0.0, 0.0)
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds_diesel,
                  method="highs")
    if not res.success:
        return np.nan
    return float(res.fun + anuidade_fixa)


def analise_breakeven(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco_base: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    n_pontos: int = 13,
    verbose: bool = True,
) -> pd.DataFrame:
    """Identifica pontos de break-even entre Diesel-puro e FV+BAT-otimo
    para 2 parametros: preco diesel e CAPEX bateria.

    Saidas:
      outputs/figuras/fig_breakeven_diesel.png
      outputs/figuras/fig_breakeven_capex_bat.png
      outputs/tabelas/breakeven_pontos.csv
    """
    if verbose:
        print("  [breakeven] computando curvas de cruzamento Diesel x FV+BAT...")

    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}
    rows: List[Dict] = []

    # === BREAKEVEN 1: PRECO DO DIESEL ===
    # Faixa larga (0.5 a 18 R$/L) para captar limite inferior — se em
    # nenhum ponto Diesel compensa, FV+BAT eh robusto a preco do diesel.
    precos_diesel = np.linspace(0.5, 18.0, n_pontos)
    fig, ax = plt.subplots(figsize=(11, 6))

    for cod_cen, cen in cenarios.items():
        custos_diesel_puro = []
        custos_fv_bat = []
        for preco in precos_diesel:
            p_mod = deepcopy(p_eco_base)
            p_mod.preco_diesel_R_L = float(preco)
            custos_diesel_puro.append(_custo_diesel_puro(
                cen, meteo, p_mod, horizonte_anos, bsfc_g_kWh,
                co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv))
            out_fv = _otimizar_com_eco_modificado(
                cen, meteo, p_mod, horizonte_anos, bsfc_g_kWh,
                co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv)
            custos_fv_bat.append(out_fv["custo_anual"])

        cor = cores_cen[cod_cen]
        ax.plot(precos_diesel, np.array(custos_diesel_puro) / 1000,
                "s-", color=cor, lw=2, label=f"Diesel puro - Cen. {cod_cen}",
                alpha=0.9)
        ax.plot(precos_diesel, np.array(custos_fv_bat) / 1000,
                "o--", color=cor, lw=2,
                label=f"FV+BAT otimo - Cen. {cod_cen}", alpha=0.7)

        # Encontra cruzamento (interpola onde diff muda de sinal)
        diff = np.array(custos_diesel_puro) - np.array(custos_fv_bat)
        for k in range(len(diff) - 1):
            if diff[k] * diff[k + 1] < 0:  # mudanca de sinal
                # Interpolacao linear
                p_be = precos_diesel[k] + (precos_diesel[k + 1] - precos_diesel[k]) \
                       * (-diff[k] / (diff[k + 1] - diff[k]))
                custo_be = (custos_fv_bat[k] + custos_fv_bat[k + 1]) / 2 / 1000
                ax.scatter([p_be], [custo_be], s=200, color=cor,
                           marker="*", edgecolor="black", linewidth=1, zorder=5)
                ax.annotate(f"BE {cod_cen}\n{p_be:.2f} R$/L",
                            xy=(p_be, custo_be),
                            xytext=(p_be + 1, custo_be * 1.05),
                            fontsize=8, color=cor)
                rows.append({
                    "tipo": "preco_diesel", "cenario": cod_cen,
                    "valor_breakeven": float(p_be), "unidade": "R$/L",
                    "custo_no_breakeven_R": float(custo_be * 1000),
                })
                break
        else:
            # Nenhum cruzamento na faixa
            rows.append({
                "tipo": "preco_diesel", "cenario": cod_cen,
                "valor_breakeven": np.nan, "unidade": "R$/L",
                "custo_no_breakeven_R": np.nan,
            })

    ax.axvline(p_eco_base.preco_diesel_R_L, color="gray", ls=":",
               alpha=0.6, label=f"baseline={p_eco_base.preco_diesel_R_L:.1f} R$/L")
    ax.set_xlabel("Preco diesel (R$/L)")
    ax.set_ylabel("Custo anual (R$ mil)")
    # Verifica se houve algum cruzamento; se nao houver, anotar
    if all(np.isnan(r["valor_breakeven"]) for r in rows
           if r["tipo"] == "preco_diesel"):
        ax.text(0.5, 0.5,
                "FV+BAT compensa em TODA a faixa\n"
                "(curvas Diesel-puro sempre acima)\n"
                "==> sistema robusto ao preco do diesel",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color="#c04848", fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="#fff9c4",
                          edgecolor="#c04848", linewidth=1.5, alpha=0.9))
    ax.set_title("Break-even: Diesel puro vs FV+BAT otimo "
                 "(variando preco do diesel)\n"
                 "estrelas = ponto de cruzamento (preco minimo para "
                 "FV+BAT compensar)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fig_path = Path(base_dir) / "outputs/figuras/fig_breakeven_diesel.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # === BREAKEVEN 2: CAPEX DA BATERIA ===
    # Faixa larga (200 a 8000 R$/kWh)
    capex_bat_range = np.linspace(200.0, 8000.0, n_pontos)
    fig, ax = plt.subplots(figsize=(11, 6))

    custo_diesel_baseline = {
        cod: _custo_diesel_puro(
            cen, meteo, p_eco_base, horizonte_anos, bsfc_g_kWh,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv)
        for cod, cen in cenarios.items()
    }

    for cod_cen, cen in cenarios.items():
        custos_fv_bat = []
        for cap in capex_bat_range:
            p_mod = deepcopy(p_eco_base)
            p_mod.capex_bateria_R_kWh = float(cap)
            out_fv = _otimizar_com_eco_modificado(
                cen, meteo, p_mod, horizonte_anos, bsfc_g_kWh,
                co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv)
            custos_fv_bat.append(out_fv["custo_anual"])

        cor = cores_cen[cod_cen]
        ax.plot(capex_bat_range, np.array(custos_fv_bat) / 1000,
                "o-", color=cor, lw=2,
                label=f"FV+BAT otimo - Cen. {cod_cen}")
        ax.axhline(custo_diesel_baseline[cod_cen] / 1000,
                   color=cor, ls=":", alpha=0.6,
                   label=f"Diesel puro - Cen. {cod_cen} "
                         f"(R${custo_diesel_baseline[cod_cen]/1000:.0f}k)")

        # Cruzamento
        diff = np.array(custos_fv_bat) - custo_diesel_baseline[cod_cen]
        for k in range(len(diff) - 1):
            if diff[k] * diff[k + 1] < 0:
                cap_be = capex_bat_range[k] + (capex_bat_range[k + 1]
                          - capex_bat_range[k]) * (-diff[k]
                          / (diff[k + 1] - diff[k]))
                ax.scatter([cap_be], [custo_diesel_baseline[cod_cen] / 1000],
                           s=200, color=cor, marker="*",
                           edgecolor="black", linewidth=1, zorder=5)
                ax.annotate(f"BE {cod_cen}\n{cap_be:.0f} R$/kWh",
                            xy=(cap_be, custo_diesel_baseline[cod_cen] / 1000),
                            xytext=(cap_be + 100, custo_diesel_baseline[cod_cen] / 1000 * 1.05),
                            fontsize=8, color=cor)
                rows.append({
                    "tipo": "capex_bateria", "cenario": cod_cen,
                    "valor_breakeven": float(cap_be), "unidade": "R$/kWh",
                    "custo_no_breakeven_R": float(custo_diesel_baseline[cod_cen]),
                })
                break
        else:
            rows.append({
                "tipo": "capex_bateria", "cenario": cod_cen,
                "valor_breakeven": np.nan, "unidade": "R$/kWh",
                "custo_no_breakeven_R": np.nan,
            })

    ax.axvline(p_eco_base.capex_bateria_R_kWh, color="gray", ls=":",
               alpha=0.6,
               label=f"baseline={p_eco_base.capex_bateria_R_kWh:.0f} R$/kWh")
    ax.set_xlabel("CAPEX bateria (R$/kWh)")
    ax.set_ylabel("Custo anual (R$ mil)")
    if all(np.isnan(r["valor_breakeven"]) for r in rows
           if r["tipo"] == "capex_bateria"):
        ax.text(0.5, 0.5,
                "FV+BAT compensa para QUALQUER CAPEX\n"
                "na faixa testada\n"
                "(quando bateria fica cara, LP a remove)",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color="#c04848", fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="#fff9c4",
                          edgecolor="#c04848", linewidth=1.5, alpha=0.9))
    ax.set_title("Break-even: CAPEX maximo da bateria para FV+BAT "
                 "ainda compensar Diesel puro\n"
                 "estrelas = preco maximo aceitavel da bateria",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fig_path = Path(base_dir) / "outputs/figuras/fig_breakeven_capex_bat.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "breakeven_pontos.csv", index=False)

    if verbose:
        print("  [breakeven] OK -> 2 figuras + CSV")
        for _, row in df.iterrows():
            v = row["valor_breakeven"]
            v_str = f"{v:.2f}" if not np.isnan(v) else "n/a"
            print(f"    Cen {row['cenario']} {row['tipo']}: "
                  f"breakeven em {v_str} {row['unidade']}")
    return df


# ===========================================================================
# 4. DIAGRAMA DO PROBLEMA LP
# ===========================================================================
def gerar_diagrama_lp(base_dir: str, verbose: bool = True) -> str:
    """Gera figura conceitual unica explicando a estrutura do MILP sazonal:
    - 17 variaveis (4 capacidades + 1 binario diesel + 12 fluxos sazonais)
    - 15 restricoes (6 por estacao + R5 anual + R7/R8 acoplamento diesel)
    - funcao objetivo (custo anualizado)

    Saida: outputs/figuras/fig_diagrama_lp.png
    """
    if verbose:
        print("  [diagrama-lp] gerando figura conceitual do MILP sazonal...")

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Cores
    cor_dim = "#1565c0"     # azul: variaveis de dimensionamento
    cor_flx = "#fb8c00"     # laranja: variaveis de fluxo
    cor_res = "#c62828"     # vermelho: restricoes
    cor_obj = "#2e7d32"     # verde: objetivo

    # === TITULO ===
    ax.text(50, 96, "Estrutura do MILP sazonal (scipy.milp / HiGHS)",
            fontsize=14, ha="center", va="center", fontweight="bold")
    ax.text(50, 92,
            "min c^T x   s.a.  A_ub x <= b_ub,   y_dsl in {0,1},   x_lo <= x <= x_up",
            fontsize=11, ha="center", va="center",
            family="monospace", style="italic", color="#444444")

    # === BLOCO 1: VARIAVEIS DE DECISAO ===
    box1 = mpatches.FancyBboxPatch(
        (3, 54), 30, 33, boxstyle="round,pad=0.5",
        linewidth=1.5, edgecolor="black", facecolor="#e3f2fd")
    ax.add_patch(box1)
    ax.text(18, 85, "Variaveis (17)", fontsize=11, ha="center",
            fontweight="bold", color=cor_dim)
    ax.text(18, 82, "CAPACIDADES (4):",
            fontsize=8.5, ha="center", color=cor_dim, fontweight="bold")
    ax.text(5, 79.5, "x_FV  [kWp]  FV TOPCon", fontsize=7.5, family="monospace")
    ax.text(5, 77.5, "x_BAT [kWh]  bateria LFP", fontsize=7.5, family="monospace")
    ax.text(5, 75.5, "x_EOL [kW]   eolica (=0 RN)", fontsize=7.5, family="monospace")
    ax.text(5, 73.5, "x_HID [kW]   hidrocinetica", fontsize=7.5, family="monospace")
    ax.text(18, 71, "BINARIO (1):",
            fontsize=8.5, ha="center", color="#9b5de5", fontweight="bold")
    ax.text(5, 68.5, "y_dsl in {0,1}  diesel ON/OFF",
            fontsize=7.5, family="monospace")
    ax.text(18, 66, "FLUXOS SAZONAIS (12 = 6 x 2 estacoes):",
            fontsize=8.5, ha="center", color=cor_flx, fontweight="bold")
    ax.text(5, 63.5, "E_fv_dir_s  FV->carga (umida,seca)",
            fontsize=7.5, family="monospace")
    ax.text(5, 61.5, "E_fv_bat_s  FV->bateria", fontsize=7.5, family="monospace")
    ax.text(5, 59.5, "E_eol_s     eolica utilizada", fontsize=7.5, family="monospace")
    ax.text(5, 57.5, "E_hid_s     hidro utilizada", fontsize=7.5, family="monospace")
    ax.text(5, 55.5, "E_bat_s_s   saida da bateria", fontsize=7.5, family="monospace")
    ax.text(5, 54.0, "E_dsl_s     diesel direto", fontsize=7.5, family="monospace")

    # === BLOCO 2: RESTRICOES (R1-R8) ===
    box2 = mpatches.FancyBboxPatch(
        (37, 28), 35, 59, boxstyle="round,pad=0.5",
        linewidth=1.5, edgecolor="black", facecolor="#ffebee")
    ax.add_patch(box2)
    ax.text(54.5, 85, "15 Restricoes (9 classes)", fontsize=11, ha="center",
            fontweight="bold", color=cor_res)

    restricoes = [
        ("R1_s", "E_fv_dir_s + E_fv_bat_s <= Y_fv_s * x_FV",
                 "Geracao FV sazonal limitada (umida, seca)"),
        ("R2_s", "E_fv_dir_s <= E_dia_s",
                 "FV direto limitado pela demanda diurna"),
        ("R3_s", "E_eol_s <= Y_eol_s * frac_eol * x_EOL",
                 "Eolica sazonal (=0 no Rio Negro)"),
        ("R3h_s", "E_hid_s <= Y_hid_s * frac_hid * x_HID",
                 "Hidrocinetica sazonal (Smart Free Stream)"),
        ("R4_s", "E_bat_s_s <= eta_rt * E_fv_bat_s",
                 "Round-trip da bateria (eta_rt = 0,95)"),
        ("R6_s", "E_fv_dir + E_eol + E_hid + E_bat + E_dsl >= E_carga_s",
                 "Balanco sazonal (umida + seca = anual)"),
        ("R5",   "sum_s E_bat_s_s <= 250 * 0,80 * x_BAT",
                 "Throughput ANUAL (ciclos x DoD x cap)"),
        ("R7",   "sum_s E_dsl_s <= M * y_dsl",
                 "Big-M: diesel so opera se y_dsl=1"),
        ("R8",   "sum_s E_dsl_s >= E_dsl_min * y_dsl",
                 "Carga minima (30% por 100h, se y_dsl=1)"),
    ]
    y0 = 81
    for cod, formula, descr in restricoes:
        ax.text(39, y0, f"[{cod}]", fontsize=8, color=cor_res,
                fontweight="bold", family="monospace")
        ax.text(43.5, y0, formula, fontsize=7, family="monospace",
                color="#333333")
        ax.text(39, y0 - 1.7, descr, fontsize=6.8, color="#666666",
                style="italic")
        y0 -= 6

    # === BLOCO 3: FUNCAO OBJETIVO ===
    box3 = mpatches.FancyBboxPatch(
        (76, 54), 21, 33, boxstyle="round,pad=0.5",
        linewidth=1.5, edgecolor="black", facecolor="#e8f5e9")
    ax.add_patch(box3)
    ax.text(86.5, 85, "Funcao Objetivo", fontsize=11, ha="center",
            fontweight="bold", color=cor_obj)
    ax.text(86.5, 82, "minimizar custo\nanualizado (R$/ano)",
            fontsize=8.5, ha="center")
    ax.text(86.5, 75,
            "= (CRF+OM)_FV  * x_FV\n"
            "+ (CRF+OM)_BAT * x_BAT\n"
            "+ (CRF+OM)_EOL * x_EOL\n"
            "+ (CRF+OM)_HID * x_HID\n"
            "+ c_dsl * sum_s E_dsl_s\n"
            "+ N_partidas * y_dsl\n"
            "+ Anuidade fixa diesel",
            fontsize=7, ha="center", family="monospace",
            color="#333333")
    ax.text(86.5, 60, "x* = arg min  c^T x",
            fontsize=8.5, ha="center", family="monospace",
            fontweight="bold", color=cor_obj)
    ax.text(86.5, 57,
            "Decomposicao\numida/seca\n(Manaus)",
            fontsize=7, ha="center", color="#666666",
            style="italic")

    # === BLOCO 4: PARAMETROS EXOGENOS ===
    box4 = mpatches.FancyBboxPatch(
        (3, 28), 30, 22, boxstyle="round,pad=0.5",
        linewidth=1.5, edgecolor="black", facecolor="#fff8e1")
    ax.add_patch(box4)
    ax.text(18, 47, "Parametros exogenos (TMY + economia)",
            fontsize=10, ha="center", fontweight="bold",
            color="#f57c00")
    ax.text(5, 43.5,
            "TMY Manaus (8760 h):  Y_fv_s, Y_eol_s, Y_hid_s\n"
            "                       GHI, T_amb, vento, v_rio\n"
            "Demanda: E_carga_s, E_dia_s, E_noite_s\n\n"
            "CAPEX (R$/Wp, R$/kWh, R$/kW) — efetivo (RN)\n"
            "CRFs (vida util x taxa desconto real)\n"
            "Preco diesel (R$/L) + custo CO2 (R$/ton)",
            fontsize=7.5, family="monospace")

    # === BLOCO 5: SAIDA (POS-OTIMO) ===
    box5 = mpatches.FancyBboxPatch(
        (37, 6), 60, 18, boxstyle="round,pad=0.5",
        linewidth=1.5, edgecolor="black", facecolor="#e8eaf6")
    ax.add_patch(box5)
    ax.text(67, 21, "Saidas do MILP -> verificacao horaria pos-otimo",
            fontsize=11, ha="center", fontweight="bold",
            color="#3949ab")
    ax.text(40, 17,
            "* Dimensionamento: (x_FV*, x_BAT*, x_EOL*, x_HID*, y_dsl*)\n"
            "* Despacho sazonal: (E_fv_dir, E_fv_bat, E_eol, E_hid, E_bat_s, E_dsl)\n"
            "  por estacao (umida + seca)\n"
            "* Custo anualizado, c_ex, CAPEX, fracao renovavel\n"
            "* Precos duais (relaxacao LP) das 9 classes de restricao\n"
            "* VERIFICACAO 8760h: roda LP horario com x* fixo, re-avalia c_ex",
            fontsize=7.5, family="monospace")

    # === SETAS ===
    arrow_kw = dict(arrowstyle="->", lw=1.5, color="#444444")
    ax.annotate("", xy=(36, 70), xytext=(33, 70), arrowprops=arrow_kw)
    ax.annotate("", xy=(76, 70), xytext=(72, 70), arrowprops=arrow_kw)
    ax.annotate("", xy=(36, 39), xytext=(33, 39), arrowprops=arrow_kw)
    ax.annotate("", xy=(67, 26), xytext=(67, 28.5), arrowprops=arrow_kw)

    # === RODAPE ===
    ax.text(50, 2,
            "Solver: scipy.optimize.milp method='highs' (HiGHS branch-and-bound) "
            "|  y_dsl binario; relaxacao LP usada para duais e analises auxiliares.",
            fontsize=8.5, ha="center", color="#444444", style="italic")

    plt.tight_layout()
    fig_path = Path(base_dir) / "outputs/figuras/fig_diagrama_lp.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [diagrama-lp] OK -> {fig_path.name}")
    return str(fig_path)


# ===========================================================================
# 5. RESTRICOES ATIVAS — figura visual de slacks
# ===========================================================================
def gerar_figura_restricoes_ativas(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    verbose: bool = True,
) -> pd.DataFrame:
    """Gera figura visualizando os slacks normalizados das 6 restricoes
    em cada cenario. Restricao ativa = slack proximo de zero (governa o
    otimo). Restricao com folga = slack alto (sobra capacidade).

    Saida: outputs/figuras/fig_restricoes_ativas.png
           (CSV ja eh gerado por extrair_precos_duais)
    """
    if verbose:
        print("  [restr-ativas] computando slacks normalizados...")

    rows: List[Dict] = []
    for cod_cen, cen in cenarios.items():
        coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv)
        c, A_ub, b_ub, bounds, _ = _construir_lp_relaxado(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica=False, permitir_hidrocinetica=True)
        res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            continue

        slacks = b_ub - A_ub @ res.x
        lhs = A_ub @ res.x
        n_restr_real = int(A_ub.shape[0])

        # Agrega slacks por classe — toma o MENOR slack normalizado das
        # 2 estacoes (proxy para "alguma estacao ativa essa restricao").
        # Filtra classes cujos indices nao existem (ex.: R9 quando alpha=0).
        for classe_id, indices in INDICES_RESTRICOES_POR_CLASSE.items():
            indices_validos = [i for i in indices if i < n_restr_real]
            if not indices_validos:
                continue
            cod, nome = NOMES_RESTRICOES[classe_id]
            slack_pcts = []
            for i in indices_validos:
                denom = max(abs(b_ub[i]), abs(lhs[i]), 1.0)
                slack_pcts.append(slacks[i] / denom * 100)
            # MIN: se uma das estacoes esta no limite, a classe e ativa
            slack_pct_min = float(min(slack_pcts))
            rows.append({
                "cenario": cod_cen,
                "restricao": cod,
                "descricao": nome,
                "slack_pct_min": slack_pct_min,
                "slack_pct_max": float(max(slack_pcts)),
                "ativa": bool(abs(slack_pct_min) < 1.0),
            })

    df = pd.DataFrame(rows)

    # === Figura: heatmap de slacks ===
    cenarios_lst = sorted(df["cenario"].unique())
    restricoes_lst = [NOMES_RESTRICOES[i][0]
                      for i in range(len(NOMES_RESTRICOES))]

    matriz = np.zeros((len(cenarios_lst), len(restricoes_lst)))
    for i, cen in enumerate(cenarios_lst):
        for j, r in enumerate(restricoes_lst):
            sub = df[(df["cenario"] == cen) & (df["restricao"] == r)]
            if not sub.empty:
                matriz[i, j] = sub["slack_pct_min"].values[0]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    # Cor: vermelho = ativa (slack pequeno), verde = folga
    im = ax.imshow(matriz, aspect="auto", cmap="RdYlGn",
                   vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(restricoes_lst)))
    ax.set_xticklabels(
        [f"{r}\n{NOMES_RESTRICOES[k][1][:18]}"
         for k, r in enumerate(restricoes_lst)],
        fontsize=8, rotation=15, ha="right",
    )
    ax.set_yticks(np.arange(len(cenarios_lst)))
    ax.set_yticklabels([f"Cenario {c}" for c in cenarios_lst], fontsize=10)

    # Anotar cada celula
    for i in range(len(cenarios_lst)):
        for j in range(len(restricoes_lst)):
            v = matriz[i, j]
            cor_texto = "white" if (v < 25 or v > 75) else "black"
            label = "ATIVA" if abs(v) < 1.0 else f"{v:.1f}%"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=9, color=cor_texto, fontweight="bold")

    plt.colorbar(im, ax=ax, label="Folga normalizada (%)\n"
                 "0 = restricao ATIVA, 100 = sem efeito")
    ax.set_title("Restricoes ativas no otimo do LP\n"
                 "(folga = b_ub - A_ub*x*; cenarios x restricoes)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()

    fig_path = Path(base_dir) / "outputs/figuras/fig_restricoes_ativas.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # CSV (atualiza o anterior com a versao normalizada)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "restricoes_ativas_detalhada.csv", index=False)

    if verbose:
        print(f"  [restr-ativas] OK -> {fig_path.name}")
        for cen in cenarios_lst:
            ativas = df[(df["cenario"] == cen) & df["ativa"]]["restricao"].tolist()
            print(f"    Cenario {cen}: ativas = {ativas}")
    return df


# ===========================================================================
# 6. SWEEP DE SHARE RENOVAVEL IMPOSTO (FV+BAT vs Diesel %)
# ===========================================================================
def sweep_share_renovavel(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    n_pontos: int = 11,
    verbose: bool = True,
) -> pd.DataFrame:
    """Para cada cenario, varre uma MISTURA FORCADA entre FV+BAT e Diesel:
    'forcar X% da demanda atendida por diesel' (com restricoes opostas:
    E_dsl >= X * E_carga AND E_dsl <= X * E_carga, igualdade implicita).

    A meta 'share_renov' varia de 0% (so diesel) a 100% (so renovavel).

    Mostra:
      - como c_ex varia com a mistura forcada
      - como (FV*, BAT*) sao dimensionados para cada mix
      - emissoes CO2 vs renovabilidade
      - 'preco da descarbonizacao' (custo marginal de eliminar diesel)

    Saidas:
      outputs/figuras/fig_sweep_share_renovavel.png  (4 paineis)
      outputs/tabelas/sweep_share_renovavel.csv
    """
    if verbose:
        print(f"  [share-sweep] varrendo {n_pontos} mixes FV+BAT vs Diesel "
              f"x {len(cenarios)} cenarios "
              f"= {n_pontos * len(cenarios)} otimizacoes...")

    shares_renov = np.linspace(0.0, 1.0, n_pontos)
    rows: List[Dict] = []

    for cod_cen, cen in cenarios.items():
        for share in shares_renov:
            # Constroi MILP relaxado (continuo) base
            coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                           bonus_PR_fv=bonus_PR_fv)
            c_obj, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
                coef, p_eco, horizonte_anos,
                co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
                permitir_eolica=False, permitir_hidrocinetica=True)

            # IGUALDADE: sum_s E_dsl_s == (1 - share) * E_carga
            # Implementada como par de inequacoes em A_ub:
            #   (a)  sum_s E_dsl_s <=  (1 - share) * E_carga + tol
            #   (b) -sum_s E_dsl_s <= -(1 - share) * E_carga + tol
            target_dsl = (1.0 - share) * coef.E_carga_kWh
            tol = 1e-3 * max(coef.E_carga_kWh, 1.0)
            row_ub = np.zeros(N_VAR_MILP)
            row_lb = np.zeros(N_VAR_MILP)
            for s in SEASON_NAMES:
                row_ub[IDX_MILP[f"E_dsl_{s}"]] = 1.0
                row_lb[IDX_MILP[f"E_dsl_{s}"]] = -1.0
            A_ub = np.vstack([A_ub, row_ub, row_lb])
            b_ub = np.append(b_ub, [target_dsl + tol, -target_dsl + tol])

            res = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                          method="highs")
            if not res.success:
                rows.append({
                    "cenario": cod_cen,
                    "share_renov_target": float(share),
                    "share_renov_real": np.nan,
                    "x_FV": np.nan, "x_BAT": np.nan, "x_HID": np.nan,
                    "E_dsl_kWh": np.nan,
                    "custo_anual_R": np.nan, "c_ex": np.nan,
                    "CAPEX_R": np.nan, "CO2_ton_ano": np.nan,
                    "status": "infeasible",
                })
                continue

            sol = _agregar_solucao(res.x)
            x_fv = sol["x_FV"]
            x_bat = sol["x_BAT"]
            x_hid = sol["x_HID"]
            E_dsl = sol["E_dsl"]
            custo_total = float(res.fun + anuidade_fixa)
            capex = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                     + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                     + x_hid * p_eco.capex_hidro_R_kW_efetivo
                     + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
            share_real = 1.0 - E_dsl / coef.E_carga_kWh
            co2_ton = E_dsl * co2_g_kWh / 1e6  # g -> ton

            rows.append({
                "cenario": cod_cen,
                "share_renov_target": float(share),
                "share_renov_real": float(share_real),
                "x_FV": x_fv, "x_BAT": x_bat, "x_HID": x_hid,
                "E_dsl_kWh": E_dsl,
                "custo_anual_R": custo_total,
                "c_ex": custo_total / coef.E_carga_kWh if coef.E_carga_kWh > 0 else 0,
                "CAPEX_R": capex,
                "CO2_ton_ano": co2_ton,
                "status": "ok",
            })
        if verbose:
            print(f"    Cenario {cod_cen} ok ({n_pontos} pontos)")

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sweep_share_renovavel.csv", index=False)

    # === Figura: 4 paineis ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}

    # (1) c_ex vs share renovavel
    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
        x_pct = sub["share_renov_target"] * 100
        axes[0, 0].plot(x_pct, sub["c_ex"], "o-",
                        color=cores_cen[cod_cen], lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
        # Marca o ponto onde a curva 'rompe' (custo comeca a subir)
        c_ex_min = sub["c_ex"].min()
        idx_min = sub["c_ex"].idxmin()
        share_otim = sub.loc[idx_min, "share_renov_target"] * 100
        axes[0, 0].scatter([share_otim], [c_ex_min], s=180,
                           color=cores_cen[cod_cen], marker="*",
                           edgecolor="black", linewidth=1, zorder=5)
        axes[0, 0].annotate(f"otimo livre\n{share_otim:.0f}%",
                            xy=(share_otim, c_ex_min),
                            xytext=(share_otim - 25, c_ex_min * 1.05),
                            fontsize=8, color=cores_cen[cod_cen])

    axes[0, 0].set_xlabel("Share renovavel imposto (%)\n"
                          "= (FV+BAT) / (FV+BAT+Diesel) na carga")
    axes[0, 0].set_ylabel("c_ex (R$/kWh_ex)")
    axes[0, 0].set_title("Custo exergetico vs meta renovavel\n"
                         "(estrelas = otimo livre, sem restricao)",
                         fontweight="bold")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    # (2) Dimensionamento (FV* e BAT*) vs share renovavel
    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
        x_pct = sub["share_renov_target"] * 100
        axes[0, 1].plot(x_pct, sub["x_FV"], "o-",
                        color=cores_cen[cod_cen], lw=2, markersize=6,
                        label=f"FV - Cen. {cod_cen}")
        axes[0, 1].plot(x_pct, sub["x_BAT"], "s--",
                        color=cores_cen[cod_cen], lw=1.6, markersize=5,
                        alpha=0.7, label=f"BAT - Cen. {cod_cen}")
    axes[0, 1].set_xlabel("Share renovavel imposto (%)")
    axes[0, 1].set_ylabel("Dimensionamento")
    axes[0, 1].set_title("FV otimo (kWp) e BAT otimo (kWh)\n"
                         "para atingir cada meta renovavel",
                         fontweight="bold")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend(fontsize=7, ncol=3)

    # (3) CAPEX vs share renovavel
    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
        x_pct = sub["share_renov_target"] * 100
        axes[1, 0].plot(x_pct, sub["CAPEX_R"] / 1000, "o-",
                        color=cores_cen[cod_cen], lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
    axes[1, 0].set_xlabel("Share renovavel imposto (%)")
    axes[1, 0].set_ylabel("CAPEX (R$ mil)")
    axes[1, 0].set_title("Investimento inicial necessario", fontweight="bold")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    # (4) CO2 emitido vs share renovavel
    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
        x_pct = sub["share_renov_target"] * 100
        axes[1, 1].plot(x_pct, sub["CO2_ton_ano"], "o-",
                        color=cores_cen[cod_cen], lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
    axes[1, 1].set_xlabel("Share renovavel imposto (%)")
    axes[1, 1].set_ylabel("CO2 emitido (ton/ano)")
    axes[1, 1].set_title("Emissoes anuais de CO2", fontweight="bold")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()
    axes[1, 1].axhline(0, color="gray", ls=":", alpha=0.5)

    fig.suptitle("Sweep de share renovavel: FV+BAT vs Diesel\n"
                 "'qual a melhor mistura percentual?' — varre 0% a 100% "
                 "renovavel forcado",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = Path(base_dir) / "outputs/figuras/fig_sweep_share_renovavel.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [share-sweep] OK -> {fig_path.name}")
        # Resumo do otimo livre por cenario
        for cod_cen in sorted(df["cenario"].unique()):
            sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
            idx = sub["c_ex"].idxmin()
            row = sub.loc[idx]
            # custo de forcar 100% vs otimo livre
            row_100 = sub[sub["share_renov_target"] >= 0.999]
            penalty = (row_100["c_ex"].iloc[0] - row["c_ex"]) if not row_100.empty else 0
            print(f"    Cen {cod_cen}: otimo livre @ {row['share_renov_real']*100:.1f}% "
                  f"renov (c_ex={row['c_ex']:.3f}); forcar 100% custa "
                  f"+{penalty:.3f} R$/kWh ({penalty/row['c_ex']*100:.1f}% mais)")
    return df


# ===========================================================================
# 7. INVARIANCIA DA ORDEM (nota tecnica de robustez)
# ===========================================================================
def verificar_invariancia_ordem(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    verbose: bool = True,
) -> pd.DataFrame:
    """Verifica empiricamente que a ordem das variaveis e das restricoes
    NAO afeta o otimo do LP (propriedade fundamental: convexidade =>
    otimo unico, independente da ordenacao).

    Roda 4 permutacoes do mesmo problema:
      1. Ordem original (FV, BAT, EOL, ...)
      2. Diesel-primeiro (E_dsl, x_BAT, x_FV, ...)
      3. Reversa total (variaveis e restricoes invertidas)
      4. Aleatoria (seed fixo p/ reprodutibilidade)

    Para cada cenario, deve retornar (custo, FV*, BAT*) IDENTICOS.

    Saidas:
      outputs/figuras/fig_invariancia_ordem.png — barras comparativas
      outputs/tabelas/invariancia_ordem.csv      — tabela com 4 ordens
    """
    if verbose:
        print("  [invariancia] verificando ordem-invariancia "
              "(17 vars MILP relaxado, 4 permutacoes)...")

    # 4 permutacoes geradas programaticamente para o MILP de 17 vars
    rng = np.random.default_rng(42)
    perm_orig = list(range(N_VAR_MILP))
    perm_diesel_first = (
        [IDX_MILP["y_dsl"]]
        + [i for i in range(N_VAR_MILP) if i != IDX_MILP["y_dsl"]]
    )
    perm_reversa = list(range(N_VAR_MILP - 1, -1, -1))
    perm_aleat = list(rng.permutation(N_VAR_MILP))
    permutacoes = {
        "1. Original":      perm_orig,
        "2. Diesel-first":  perm_diesel_first,
        "3. Reversa":       perm_reversa,
        "4. Aleatoria":     perm_aleat,
    }
    rows: List[Dict] = []
    for cod_cen, cen in cenarios.items():
        coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv)
        c_obj, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica=False, permitir_hidrocinetica=True)
        # Detecta numero real de restricoes (15 sem R9 ou 16 com R9)
        n_restr_real = int(A_ub.shape[0])
        perm_r_orig = list(range(n_restr_real))
        perm_r_reversa = list(range(n_restr_real - 1, -1, -1))
        perm_r_aleat = list(rng.permutation(n_restr_real))
        perm_restricoes = {
            "1. Original":      perm_r_orig,
            "2. Diesel-first":  perm_r_orig,
            "3. Reversa":       perm_r_reversa,
            "4. Aleatoria":     perm_r_aleat,
        }

        for nome_perm, perm in permutacoes.items():
            inv_perm = [perm.index(i) for i in range(N_VAR_MILP)]
            perm_r = perm_restricoes[nome_perm]
            c_p = c_obj[perm]
            A_p = A_ub[perm_r, :][:, perm]
            b_p = b_ub[perm_r]
            bounds_p = [bounds[i] for i in perm]

            res = linprog(c=c_p, A_ub=A_p, b_ub=b_p, bounds=bounds_p,
                          method="highs")
            if not res.success:
                rows.append({"cenario": cod_cen, "permutacao": nome_perm,
                             "custo_R": np.nan, "FV_kWp": np.nan,
                             "BAT_kWh": np.nan, "HID_kW": np.nan,
                             "status": "fail"})
                continue

            x_orig = res.x[inv_perm]  # remapeia para ordem original
            rows.append({
                "cenario": cod_cen,
                "permutacao": nome_perm,
                "custo_R": float(res.fun + anuidade_fixa),
                "FV_kWp": float(x_orig[IDX_MILP["x_FV"]]),
                "BAT_kWh": float(x_orig[IDX_MILP["x_BAT"]]),
                "HID_kW": float(x_orig[IDX_MILP["x_HID"]]),
                "status": "ok",
            })

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "invariancia_ordem.csv", index=False)

    # === Figura: 3 paineis (custo, FV*, BAT*) por cenario, 4 permutacoes ===
    cenarios_lst = sorted(df["cenario"].unique())
    perms_lst = list(permutacoes.keys())

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    cores_perm = ["#1f4e79", "#c04848", "#2e7d32", "#9b5de5"]
    largura = 0.20
    x_pos = np.arange(len(cenarios_lst))

    for i, perm_nome in enumerate(perms_lst):
        offset = (i - 1.5) * largura
        sub = df[df["permutacao"] == perm_nome].set_index("cenario")
        custos = [sub.loc[c, "custo_R"] / 1000 for c in cenarios_lst]
        fvs = [sub.loc[c, "FV_kWp"] for c in cenarios_lst]
        bats = [sub.loc[c, "BAT_kWh"] for c in cenarios_lst]

        axes[0].bar(x_pos + offset, custos, largura,
                    label=perm_nome, color=cores_perm[i],
                    edgecolor="black", linewidth=0.5)
        axes[1].bar(x_pos + offset, fvs, largura,
                    label=perm_nome, color=cores_perm[i],
                    edgecolor="black", linewidth=0.5)
        axes[2].bar(x_pos + offset, bats, largura,
                    label=perm_nome, color=cores_perm[i],
                    edgecolor="black", linewidth=0.5)

    for ax, ylab, titulo in zip(
        axes,
        ["Custo anual (R$ mil)", "FV* (kWp)", "BAT* (kWh)"],
        ["Custo otimo", "FV otimo", "BAT otimo"],
    ):
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"Cen. {c}" for c in cenarios_lst])
        ax.set_ylabel(ylab)
        ax.set_title(titulo, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)

    fig.suptitle("Invariancia da ordem: o LP retorna o MESMO otimo "
                 "para 4 permutacoes diferentes\n"
                 "(prova empirica de que problema convexo => otimo "
                 "unico, independente da ordenacao)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    fig_path = Path(base_dir) / "outputs/figuras/fig_invariancia_ordem.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [invariancia] OK -> {fig_path.name}")
        # Verifica que os 4 valores sao iguais por cenario (sanity check)
        for cen in cenarios_lst:
            sub = df[df["cenario"] == cen]
            custos = sub["custo_R"].dropna().values
            if len(custos) > 0:
                spread = (custos.max() - custos.min()) / custos.mean() * 100
                print(f"    Cen {cen}: spread entre 4 ordens = {spread:.2e} % "
                      f"(deve ser ~0)")
    return df


# ===========================================================================
# 8. ANALISE DE ESCALA (sizing vs demanda)
# ===========================================================================
def analise_escala(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    cenario_base: str = "A",
    fatores_escala: Optional[List[float]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Varia a demanda anual escalando o perfil horario por fatores
    multiplicativos. Mostra como (FV*, BAT*, c_ex*) escalam com o
    tamanho da carga — gera 'scaling laws' empiricas para extrapolar
    para flutuantes de qualquer porte.

    Saidas:
      outputs/figuras/fig_analise_escala.png  (4 paineis)
      outputs/tabelas/analise_escala.csv
    """
    if fatores_escala is None:
        # 0.1x ate 5x do cenario base = ~1k a ~60k kWh/ano
        fatores_escala = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

    if cenario_base not in cenarios:
        cenario_base = list(cenarios.keys())[0]
    cen_ref = cenarios[cenario_base]
    E_ref = cen_ref.consumo_anual_kWh

    if verbose:
        print(f"  [analise-escala] varrendo {len(fatores_escala)} tamanhos "
              f"(cenario base = {cenario_base}, E_ref = {E_ref:.0f} kWh/ano)...")

    rows: List[Dict] = []
    for fator in fatores_escala:
        # Cria cenario escalado
        cen_esc = Cenario(
            nome=f"{cen_ref.nome} (x{fator})",
            codigo=f"{cen_ref.codigo}_x{fator}",
            carga_kW_horaria=cen_ref.carga_kW_horaria * fator,
            area_fv_max_m2=cen_ref.area_fv_max_m2 * max(fator, 1.0),
            pot_fv_max_kWp=cen_ref.pot_fv_max_kWp * max(fator, 1.0),
            altura_hub_eolico_m=cen_ref.altura_hub_eolico_m,
            tarifa_R_kWh=cen_ref.tarifa_R_kWh,
        )
        coef = _computar_coeficientes(cen_esc, meteo, bsfc_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv)
        c_obj, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica=False, permitir_hidrocinetica=True)
        res = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                      method="highs")
        if not res.success:
            rows.append({"fator": fator, "E_carga_kWh": E_ref * fator,
                         "x_FV": np.nan, "x_BAT": np.nan, "x_HID": np.nan,
                         "c_ex": np.nan, "CAPEX_R": np.nan,
                         "status": "fail"})
            continue
        sol = _agregar_solucao(res.x)
        x_fv, x_bat, x_hid = sol["x_FV"], sol["x_BAT"], sol["x_HID"]
        custo_total = float(res.fun + anuidade_fixa)
        capex = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                 + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                 + x_hid * p_eco.capex_hidro_R_kW_efetivo
                 + coef.P_diesel_nom_kW * p_eco.capex_diesel_R_kW_efetivo)
        rows.append({
            "fator": fator,
            "E_carga_kWh": float(coef.E_carga_kWh),
            "pico_kW": float(cen_esc.pico_kW),
            "x_FV": x_fv, "x_BAT": x_bat, "x_HID": x_hid,
            "c_ex": custo_total / coef.E_carga_kWh,
            "CAPEX_R": capex,
            "custo_anual_R": custo_total,
            "status": "ok",
        })
        if verbose:
            print(f"    fator={fator:.2f}x: E={coef.E_carga_kWh:.0f} kWh/a  "
                  f"FV={x_fv:.2f} kWp  BAT={x_bat:.2f} kWh  "
                  f"HID={x_hid:.2f} kW  "
                  f"c_ex={custo_total/coef.E_carga_kWh:.3f} R$/kWh")

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "analise_escala.csv", index=False)

    df_ok = df[df["status"] == "ok"]

    # === Figura: 4 paineis ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cor_main = "#1565c0"

    # (1) FV* vs E_carga (escala log-log para ver se escala linearmente)
    axes[0, 0].loglog(df_ok["E_carga_kWh"], df_ok["x_FV"], "o-",
                      color=cor_main, lw=2, markersize=7)
    # Ajuste linear no log-log para extrair o expoente
    if len(df_ok) >= 3:
        log_x = np.log(df_ok["E_carga_kWh"].values)
        log_y = np.log(df_ok["x_FV"].values)
        slope, intercept = np.polyfit(log_x, log_y, 1)
        axes[0, 0].plot(df_ok["E_carga_kWh"],
                        np.exp(intercept) * df_ok["E_carga_kWh"]**slope,
                        "--", color="#c62828", alpha=0.6,
                        label=f"FV ~ E^{slope:.2f}")
        axes[0, 0].legend()
    axes[0, 0].set_xlabel("Demanda anual E_carga (kWh/ano, log)")
    axes[0, 0].set_ylabel("FV* otimo (kWp, log)")
    axes[0, 0].set_title("Scaling FV* vs Demanda", fontweight="bold")
    axes[0, 0].grid(alpha=0.3, which="both")

    # (2) BAT* vs E_carga
    axes[0, 1].loglog(df_ok["E_carga_kWh"], df_ok["x_BAT"], "s-",
                      color="#7e57c2", lw=2, markersize=7)
    if len(df_ok) >= 3 and (df_ok["x_BAT"] > 0).all():
        log_y = np.log(df_ok["x_BAT"].values)
        slope, intercept = np.polyfit(log_x, log_y, 1)
        axes[0, 1].plot(df_ok["E_carga_kWh"],
                        np.exp(intercept) * df_ok["E_carga_kWh"]**slope,
                        "--", color="#c62828", alpha=0.6,
                        label=f"BAT ~ E^{slope:.2f}")
        axes[0, 1].legend()
    axes[0, 1].set_xlabel("Demanda anual E_carga (kWh/ano, log)")
    axes[0, 1].set_ylabel("BAT* otimo (kWh, log)")
    axes[0, 1].set_title("Scaling BAT* vs Demanda", fontweight="bold")
    axes[0, 1].grid(alpha=0.3, which="both")

    # (3) c_ex vs E_carga (escala linear)
    axes[1, 0].plot(df_ok["E_carga_kWh"], df_ok["c_ex"], "D-",
                    color="#2e7d32", lw=2, markersize=7)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("Demanda anual E_carga (kWh/ano, log)")
    axes[1, 0].set_ylabel("c_ex* (R$/kWh_ex)")
    axes[1, 0].set_title("Custo unitario vs Demanda\n"
                         "(efeito de escala/diluicao do CAPEX fixo)",
                         fontweight="bold")
    axes[1, 0].grid(alpha=0.3)

    # (4) CAPEX vs E_carga
    axes[1, 1].loglog(df_ok["E_carga_kWh"], df_ok["CAPEX_R"] / 1000,
                      "^-", color="#ef6c00", lw=2, markersize=7)
    axes[1, 1].set_xlabel("Demanda anual E_carga (kWh/ano, log)")
    axes[1, 1].set_ylabel("CAPEX (R$ mil, log)")
    axes[1, 1].set_title("Investimento total vs Demanda",
                         fontweight="bold")
    axes[1, 1].grid(alpha=0.3, which="both")

    fig.suptitle(f"Analise de escala — sizing otimo vs demanda anual\n"
                 f"(cenario base = {cenario_base}, fatores 0.1x a 5x)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = Path(base_dir) / "outputs/figuras/fig_analise_escala.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [analise-escala] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 9. HEATMAP 2D DE SENSIBILIDADE (preco diesel x CAPEX BAT)
# ===========================================================================
def sensibilidade_2d_diesel_capex_bat(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco_base: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    n_grid: int = 8,
    verbose: bool = True,
) -> pd.DataFrame:
    """Varia simultaneamente preco_diesel e capex_bateria em malha 2D
    e mostra c_ex_otimo como heatmap, com isolinhas de iso-c_ex.

    Tempo: ~n_grid^2 LPs por cenario = 192 LPs (8x8x3). Rapido.

    Saidas:
      outputs/figuras/fig_sensibilidade_2d.png  (1 painel por cenario)
      outputs/tabelas/sensibilidade_2d.csv
    """
    if verbose:
        print(f"  [sens-2d] varrendo {n_grid}x{n_grid} grid 2D x "
              f"{len(cenarios)} cenarios = "
              f"{n_grid * n_grid * len(cenarios)} LPs...")

    diesel_range = np.linspace(4.0, 16.0, n_grid)
    capex_bat_range = np.linspace(800.0, 3500.0, n_grid)

    rows: List[Dict] = []
    matrices = {}  # cenario -> matriz n_grid x n_grid

    for cod_cen, cen in cenarios.items():
        matriz = np.full((n_grid, n_grid), np.nan)
        for i, p_d in enumerate(diesel_range):
            for j, c_b in enumerate(capex_bat_range):
                p_mod = deepcopy(p_eco_base)
                p_mod.preco_diesel_R_L = float(p_d)
                p_mod.capex_bateria_R_kWh = float(c_b)
                out = _otimizar_com_eco_modificado(
                    cen, meteo, p_mod, horizonte_anos, bsfc_g_kWh,
                    co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv)
                matriz[i, j] = out["c_ex"] if not np.isnan(out["c_ex"]) else np.nan
                rows.append({
                    "cenario": cod_cen,
                    "preco_diesel_R_L": float(p_d),
                    "capex_bat_R_kWh": float(c_b),
                    "c_ex": out["c_ex"],
                    "x_FV": out["x_FV"],
                    "x_BAT": out["x_BAT"],
                })
        matrices[cod_cen] = matriz
        if verbose:
            print(f"    Cenario {cod_cen}: ok ({n_grid*n_grid} LPs)")

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sensibilidade_2d.csv", index=False)

    # === Figura: 1 painel por cenario ===
    cenarios_lst = sorted(matrices.keys())
    fig, axes = plt.subplots(1, len(cenarios_lst),
                              figsize=(5 * len(cenarios_lst), 5))
    if len(cenarios_lst) == 1:
        axes = [axes]

    # Escala global de cor (uniformiza para comparacao)
    vmin = df["c_ex"].min()
    vmax = df["c_ex"].max()

    for ax, cod in zip(axes, cenarios_lst):
        m = matrices[cod]
        im = ax.imshow(m, origin="lower", aspect="auto",
                       extent=[capex_bat_range[0], capex_bat_range[-1],
                               diesel_range[0], diesel_range[-1]],
                       cmap="RdYlGn_r", vmin=vmin, vmax=vmax)
        # Contornos
        X, Y = np.meshgrid(capex_bat_range, diesel_range)
        cs = ax.contour(X, Y, m, colors="black", linewidths=0.6,
                         alpha=0.5, levels=8)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%.2f")

        # Marca o ponto baseline (R$11/L, R$1500/kWh)
        ax.scatter([p_eco_base.capex_bateria_R_kWh], [11.0],
                   s=200, color="#0d47a1", marker="*",
                   edgecolor="white", linewidth=1.5, zorder=5,
                   label="baseline (11 R$/L, 1500 R$/kWh)")

        ax.set_xlabel("CAPEX bateria (R$/kWh)")
        ax.set_ylabel("Preco diesel (R$/L)")
        ax.set_title(f"Cenario {cod}", fontweight="bold")
        ax.legend(loc="upper right", fontsize=7)

    cbar = fig.colorbar(im, ax=axes, orientation="horizontal",
                         shrink=0.6, pad=0.12)
    cbar.set_label("c_ex otimo (R$/kWh_ex) — verde = bom, vermelho = ruim")

    fig.suptitle("Sensibilidade 2D: c_ex otimo vs (preco diesel x CAPEX BAT)\n"
                 "Isolinhas pretas indicam regioes de iso-c_ex; estrela = "
                 "ponto operacional baseline",
                 fontsize=12, fontweight="bold")
    fig_path = Path(base_dir) / "outputs/figuras/fig_sensibilidade_2d.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  [sens-2d] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 10. ANALISE DE ORCAMENTO LIMITADO
# ===========================================================================
def analise_orcamento_limitado(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    n_orcamentos: int = 11,
    verbose: bool = True,
) -> pd.DataFrame:
    """Adiciona restricao de orcamento maximo (CAPEX_total <= B_max) e
    varre B_max de 0 ate ~1.5x do CAPEX livre. Mostra como o sistema
    otimo se ajusta ao orcamento disponivel.

    Saidas:
      outputs/figuras/fig_orcamento_limitado.png  (4 paineis)
      outputs/tabelas/orcamento_limitado.csv
    """
    if verbose:
        print(f"  [orcamento] varrendo {n_orcamentos} niveis de orcamento "
              f"x {len(cenarios)} cenarios...")

    rows: List[Dict] = []

    for cod_cen, cen in cenarios.items():
        # Primeiro acha o CAPEX livre (sem restricao de orcamento)
        coef = _computar_coeficientes(cen, meteo, bsfc_g_kWh,
                                       bonus_PR_fv=bonus_PR_fv)
        c_obj, A_ub, b_ub, bounds, anuidade_fixa = _construir_lp_relaxado(
            coef, p_eco, horizonte_anos,
            co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
            permitir_eolica=False, permitir_hidrocinetica=True)
        res_livre = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub,
                             bounds=bounds, method="highs")
        capex_diesel = (coef.P_diesel_nom_kW
                         * p_eco.capex_diesel_R_kW_efetivo)
        sol_livre = _agregar_solucao(res_livre.x)
        capex_livre = (sol_livre["x_FV"] * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                       + sol_livre["x_BAT"] * p_eco.capex_bateria_R_kWh_efetivo
                       + sol_livre["x_HID"] * p_eco.capex_hidro_R_kW_efetivo
                       + capex_diesel)

        # Varre B_max de 0.5x a 1.5x CAPEX livre
        b_min = capex_diesel + 1000.0  # garantir factibilidade minima
        b_max_max = capex_livre * 1.5
        orcamentos = np.linspace(b_min, b_max_max, n_orcamentos)

        for B_max in orcamentos:
            # Adiciona restricao: x_FV*1000*c_FV + x_BAT*c_BAT
            #                     + x_EOL*c_EOL + x_HID*c_HID <= B_max - capex_diesel
            new_row = np.zeros(N_VAR_MILP)
            new_row[IDX_MILP["x_FV"]] = 1000.0 * p_eco.capex_fv_R_Wp_efetivo
            new_row[IDX_MILP["x_BAT"]] = p_eco.capex_bateria_R_kWh_efetivo
            new_row[IDX_MILP["x_EOL"]] = p_eco.capex_eolica_R_kW_efetivo
            new_row[IDX_MILP["x_HID"]] = p_eco.capex_hidro_R_kW_efetivo
            A_aug = np.vstack([A_ub, new_row])
            b_aug = np.append(b_ub, B_max - capex_diesel)

            res = linprog(c=c_obj, A_ub=A_aug, b_ub=b_aug,
                          bounds=bounds, method="highs")
            if not res.success:
                rows.append({
                    "cenario": cod_cen,
                    "B_max_R": float(B_max),
                    "B_max_relativo": float(B_max / capex_livre),
                    "x_FV": np.nan, "x_BAT": np.nan, "x_HID": np.nan,
                    "c_ex": np.nan, "status": "infeasible"})
                continue
            sol = _agregar_solucao(res.x)
            x_fv, x_bat, x_hid = sol["x_FV"], sol["x_BAT"], sol["x_HID"]
            custo_total = float(res.fun + anuidade_fixa)
            capex_real = (x_fv * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                          + x_bat * p_eco.capex_bateria_R_kWh_efetivo
                          + x_hid * p_eco.capex_hidro_R_kW_efetivo
                          + capex_diesel)
            rows.append({
                "cenario": cod_cen,
                "B_max_R": float(B_max),
                "B_max_relativo": float(B_max / capex_livre),
                "CAPEX_realizado_R": float(capex_real),
                "x_FV": x_fv, "x_BAT": x_bat, "x_HID": x_hid,
                "c_ex": custo_total / coef.E_carga_kWh,
                "custo_anual_R": custo_total,
                "status": "ok",
            })
        if verbose:
            print(f"    Cenario {cod_cen}: CAPEX livre = R${capex_livre/1000:.0f}k, "
                  f"varrido {n_orcamentos} pontos")

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "orcamento_limitado.csv", index=False)

    # === Figura: 4 paineis ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}

    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod_cen) & (df["status"] == "ok")]
        cor = cores_cen.get(cod_cen, "#888888")

        # (1) c_ex vs B_max
        axes[0, 0].plot(sub["B_max_R"] / 1000, sub["c_ex"], "o-",
                        color=cor, lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
        # (2) FV* vs B_max
        axes[0, 1].plot(sub["B_max_R"] / 1000, sub["x_FV"], "s-",
                        color=cor, lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
        # (3) BAT* vs B_max
        axes[1, 0].plot(sub["B_max_R"] / 1000, sub["x_BAT"], "D-",
                        color=cor, lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")
        # (4) Realizado / Disponivel
        axes[1, 1].plot(sub["B_max_R"] / 1000,
                        sub["CAPEX_realizado_R"] / sub["B_max_R"] * 100,
                        "^-", color=cor, lw=2, markersize=6,
                        label=f"Cenario {cod_cen}")

    for ax, ylab, titulo in zip(
        axes.flatten(),
        ["c_ex (R$/kWh_ex)", "FV* (kWp)", "BAT* (kWh)",
         "% do orcamento usado"],
        ["Custo unitario vs Orcamento",
         "FV otimo vs Orcamento",
         "BAT otimo vs Orcamento",
         "Eficiencia de uso do orcamento"],
    ):
        ax.set_xlabel("Orcamento maximo B_max (R$ mil)")
        ax.set_ylabel(ylab)
        ax.set_title(titulo, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 1].axhline(100, color="gray", ls=":", alpha=0.5)

    fig.suptitle("Analise de orcamento limitado — sistema otimo sob "
                 "restricao financeira\n"
                 "(adiciona CAPEX_total <= B_max ao LP, varre B_max)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = Path(base_dir) / "outputs/figuras/fig_orcamento_limitado.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [orcamento] OK -> {fig_path.name}")
    return df


# ===========================================================================
# Wrapper completo
# ===========================================================================
def rodar_extensoes_otimizacao(
    cenarios: Dict[str, Cenario], meteo: pd.DataFrame,
    p_eco: ParametrosExergoEconomicos,
    horizonte_anos: int = 15,
    bsfc_g_kWh: float = 218.4,
    co2_g_kWh: float = 742.3, nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    bonus_PR_fv: float = 1.0,
    base_dir: str = ".",
    verbose: bool = True,
) -> Dict[str, object]:
    """Roda todas as 5 extensoes do Capitulo 3 em sequencia."""
    if verbose:
        print("\n" + "=" * 70)
        print("EXTENSOES DA OTIMIZACAO LP — duais + sensibilidade + "
              "break-even + diagrama")
        print("=" * 70)

    out = {}

    # 1. Precos duais + restricoes ativas
    out["precos_duais"] = extrair_precos_duais(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose)

    # 2. Sensibilidade parametrica deterministica
    out["sens_param"] = sensibilidade_parametrica_lp(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, n_pontos=11, verbose=verbose)

    # 3. Analise de break-even
    out["breakeven"] = analise_breakeven(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, n_pontos=15, verbose=verbose)

    # 4. Diagrama do problema LP (didatico)
    out["diagrama_lp"] = gerar_diagrama_lp(base_dir, verbose=verbose)

    # 5. Restricoes ativas (figura visual de slacks)
    out["restricoes_ativas"] = gerar_figura_restricoes_ativas(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose=verbose)

    # 6. Sweep de share renovavel (FV+BAT vs Diesel %)
    out["sweep_share"] = sweep_share_renovavel(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, n_pontos=11, verbose=verbose)

    # 7. Verificacao da invariancia da ordem (nota tecnica)
    out["invariancia_ordem"] = verificar_invariancia_ordem(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose=verbose)

    # 8. Analise de escala (sizing vs demanda)
    out["analise_escala"] = analise_escala(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose=verbose)

    # 9. Heatmap 2D de sensibilidade (preco diesel x CAPEX BAT)
    out["sens_2d"] = sensibilidade_2d_diesel_capex_bat(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose=verbose)

    # 10. Analise de orcamento limitado
    out["orcamento"] = analise_orcamento_limitado(
        cenarios, meteo, p_eco, horizonte_anos, bsfc_g_kWh,
        co2_g_kWh, nox_g_kWh, fuligem_g_kWh, bonus_PR_fv,
        base_dir, verbose=verbose)

    if verbose:
        print("=" * 70)
        print("Todas as 10 extensoes do LP concluidas.")
        print("=" * 70)
    return out
