"""
sobol_analysis.py - Analise de sensibilidade Sobol (variance-based).

Objetivo: complementar o MC v2 (correlacao de Spearman) com indices de
sensibilidade baseados em decomposicao de variancia. Enquanto o tornado
de Spearman captura correlacao rank-a-rank, os indices de Sobol quantificam
exatamente que fracao da variancia de c_ex e atribuivel a cada parametro
(S1, efeito principal) e quanto inclui interacoes (ST, efeito total).

Metodologia
-----------
1. Gera amostras via sequencia de Sobol+Saltelli (quasi-Monte Carlo) em
   [0,1]^k.
2. Transforma cada coluna via inversa da CDF para a distribuicao real do
   parametro (triangular ou uniforme - reaproveitadas de monte_carlo.DISTRIBUICOES).
3. Para cada amostra, avalia c_ex com dispatch fixo (mesmo dimensionamento
   otimo do MC v2).
4. Calcula S1 (first-order), ST (total) via SALib.analyze.sobol.

Formulas (para referencia)
---------------------------
  S_i  = Var[ E[Y | X_i] ] / Var[Y]
  ST_i = 1 - Var[ E[Y | X_~i] ] / Var[Y]
       = S_i + soma das interacoes envolvendo X_i

Interpretacao:
  - S_i grande (>0.1): X_i explica sozinha >10% da variancia.
  - ST_i >> S_i: X_i atua principalmente via interacoes.
  - soma(S_i) ~ 1: modelo quase aditivo (interacoes pequenas).
  - soma(S_i) << 1: interacoes fortes (modelo nao-linear no espaco dos parametros).

Saidas em outputs/sobol/
-------------------------
  sobol_amostras.csv       matriz de entrada pos-transformacao
  sobol_c_ex.csv           vetor Y (c_ex) para cada cenario
  sobol_indices.csv        S1, ST, conf_95 por parametro/cenario
  relatorio_sobol.md
  fig_sobol_barras.png     S1 e ST lado a lado por cenario
  fig_sobol_vs_spearman.png  comparacao com tornado de Spearman do MC v2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
_BASE = _SCRIPT_DIR.parent

from cenarios import construir_cenarios
from configuracoes import POR_CODIGO, POR_NOME
from despacho import simular_despacho
from exergoeconomia import ParametrosExergoEconomicos, analisar_sistema
from meteorologia import gerar_tmy_manaus
from monte_carlo import (DISTRIBUICOES, construir_modelos_otimos,
                         montar_config_otima)
from plot_style import CORES_SINAL, aplicar_estilo

from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample


OUT_DIR = _BASE / "outputs" / "sobol"

# Ordem dos parametros deve ser estavel (dict preserva ordem de insercao)
PARAMS: List[str] = list(DISTRIBUICOES.keys())
K = len(PARAMS)


# ---------------------------------------------------------------------------
# Transformacao inversa (uniforme [0,1] -> distribuicao real)
# ---------------------------------------------------------------------------
def _inv_cdf(u: np.ndarray, nome: str) -> np.ndarray:
    spec = DISTRIBUICOES[nome]
    tipo = spec["tipo"]
    args = spec["args"]
    if tipo == "triangular":
        lo, mode, hi = args
        c = (mode - lo) / (hi - lo)
        return stats.triang.ppf(u, c=c, loc=lo, scale=hi - lo)
    if tipo == "uniform":
        lo, hi = args
        return lo + u * (hi - lo)
    raise ValueError(f"Tipo desconhecido: {tipo}")


def gerar_amostras_sobol(N: int, seed: int = 42) -> np.ndarray:
    """Gera matriz (N*(k+2), k) com amostras na distribuicao real.

    calc_second_order=False -> N*(k+2) rows; suficiente para S1 e ST.
    """
    problem = {
        "num_vars": K,
        "names": PARAMS,
        "bounds": [[0.0, 1.0]] * K,
    }
    u = sobol_sample.sample(problem, N, calc_second_order=False,
                             seed=seed, scramble=True)
    x = np.empty_like(u)
    for j, nome in enumerate(PARAMS):
        x[:, j] = _inv_cdf(u[:, j], nome)
    return x, problem


# ---------------------------------------------------------------------------
# Avaliacao do modelo
# ---------------------------------------------------------------------------
def avaliar_cenario(cod: str, X: np.ndarray) -> np.ndarray:
    """Avalia c_ex para cada linha de X no cenario cod (dispatch fixo)."""
    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    cen = cenarios[cod]
    fv, eolica, bateria, diesel, _, hidro = construir_modelos_otimos(cod)
    cfg = montar_config_otima(cod)
    POR_CODIGO[cfg.codigo] = cfg
    POR_NOME.setdefault(cfg.nome, cfg)
    r = simular_despacho(cfg, cen, meteo, fv, eolica, bateria, diesel,
                          hidro=hidro)

    n = X.shape[0]
    Y = np.zeros(n)
    t0 = time.time()
    for i in range(n):
        params = ParametrosExergoEconomicos(
            taxa_desconto_real=float(X[i, PARAMS.index("taxa_desconto_real")]),
            vida_projeto_anos=15,
            capex_fv_R_Wp=float(X[i, PARAMS.index("capex_fv_R_Wp")]),
            capex_bateria_R_kWh=float(X[i, PARAMS.index("capex_bateria_R_kWh")]),
            preco_diesel_R_L=float(X[i, PARAMS.index("preco_diesel_R_L")]),
            custo_CO2_R_ton=float(X[i, PARAMS.index("custo_CO2_R_ton")]),
        )
        a = analisar_sistema(r, cen, fv, eolica, bateria, diesel, params,
                              hidro=hidro)
        Y[i] = a.custo_exergia_global_R_por_kWh
        if (i + 1) % max(n // 10, 1) == 0:
            dt = time.time() - t0
            print(f"  [{cod}] {i+1:5d}/{n}   {dt:5.1f}s", end="\r")
    print()
    return Y


# ---------------------------------------------------------------------------
# Analise Sobol
# ---------------------------------------------------------------------------
def analisar_sobol(problem: Dict, Y: np.ndarray, seed: int = 42) -> Dict:
    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                                 print_to_console=False, seed=seed)
    return Si


def consolidar_indices(Si_por_cenario: Dict[str, Dict]) -> pd.DataFrame:
    linhas = []
    for cod, Si in Si_por_cenario.items():
        for j, nome in enumerate(PARAMS):
            linhas.append({
                "cenario": cod,
                "parametro": nome,
                "S1": float(Si["S1"][j]),
                "S1_conf": float(Si["S1_conf"][j]),
                "ST": float(Si["ST"][j]),
                "ST_conf": float(Si["ST_conf"][j]),
                "ST_menos_S1": float(Si["ST"][j] - Si["S1"][j]),
            })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_barras_sobol(df: pd.DataFrame, out: Path) -> None:
    """Barras S1 e ST lado a lado, um painel por cenario."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub = df[df["cenario"] == cod].copy()
        sub = sub.sort_values("ST", ascending=True)
        y = np.arange(len(sub))
        h = 0.4
        ax.barh(y - h/2, sub["S1"], height=h, color=CORES_SINAL["S1"],
                label="S1 (principal)", edgecolor="black", linewidth=0.4)
        ax.errorbar(sub["S1"], y - h/2, xerr=sub["S1_conf"], fmt="none",
                     color="black", capsize=2, linewidth=0.6)
        ax.barh(y + h/2, sub["ST"], height=h, color=CORES_SINAL["ST"],
                label="ST (total)", edgecolor="black", linewidth=0.4)
        ax.errorbar(sub["ST"], y + h/2, xerr=sub["ST_conf"], fmt="none",
                     color="black", capsize=2, linewidth=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["parametro"], fontsize=9)
        ax.set_xlabel("Indice de Sobol")
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(f"Cenario {cod}")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Indices de Sobol - decomposicao de variancia de c_ex")
    fig.tight_layout()
    caminho = out / "fig_sobol_barras.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_comparacao_spearman(df_sobol: pd.DataFrame,
                                out: Path) -> None:
    """Compara |rho Spearman| do MC v2 com ST do Sobol, por cenario.

    Se o MC v2 existir em outputs/monte_carlo/monte_carlo_resultados.csv,
    le e computa |rho|. Caso contrario, pula.
    """
    csv_mc = _BASE / "outputs" / "monte_carlo" / "monte_carlo_resultados.csv"
    if not csv_mc.exists():
        print(f"[aviso] {csv_mc} nao encontrado; pulando comparacao Spearman.")
        return
    mc = pd.read_csv(csv_mc)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub_mc = mc[mc["cenario"] == cod]
        rho_abs = {
            p: abs(sub_mc[p].corr(sub_mc["c_ex_R_kWh"], method="spearman"))
            for p in PARAMS
        }
        sub_sob = df_sobol[df_sobol["cenario"] == cod].set_index("parametro")
        ordem = sorted(PARAMS, key=lambda p: sub_sob.loc[p, "ST"])
        y = np.arange(len(ordem))
        h = 0.4
        ax.barh(y - h/2, [rho_abs[p] for p in ordem], height=h,
                color=CORES_SINAL["negativo"], label="|rho| Spearman",
                edgecolor="black", linewidth=0.4)
        ax.barh(y + h/2, [sub_sob.loc[p, "ST"] for p in ordem], height=h,
                color=CORES_SINAL["ST"], label="ST Sobol",
                edgecolor="black", linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(ordem, fontsize=9)
        ax.set_xlabel("Indice")
        ax.set_title(f"Cenario {cod}")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Sensibilidade: |rho| Spearman (MC v2) vs ST Sobol")
    fig.tight_layout()
    caminho = out / "fig_sobol_vs_spearman.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# Relatorio markdown
# ---------------------------------------------------------------------------
def gerar_relatorio(df: pd.DataFrame,
                     soma_S1: Dict[str, float],
                     var_Y: Dict[str, float],
                     N_base: int,
                     n_avals: int,
                     out: Path) -> None:
    linhas = [
        "# Analise de sensibilidade Sobol (variance-based)",
        "",
        f"N base (Saltelli): **{N_base}**    |    N total por cenario: "
        f"**{n_avals}**    |    3 cenarios.",
        "",
        "## Parametros e distribuicoes",
        "",
        "Amostragem via sequencia de Sobol em [0,1]^k + transformacao por "
        "inversa da CDF.",
        "",
        "| Parametro | Distribuicao | Faixa |",
        "|---|---|---|",
    ]
    for nome, spec in DISTRIBUICOES.items():
        args = spec["args"]
        if spec["tipo"] == "triangular":
            faixa = f"Triangular({args[0]}, {args[1]}, {args[2]})"
        else:
            faixa = f"Uniforme({args[0]}, {args[1]})"
        linhas.append(f"| {nome} | {spec['tipo']} | {faixa} |")

    linhas += [
        "",
        "## Indices Sobol por cenario",
        "",
        "**S1**: efeito principal (fracao da variancia de Y explicada sozinho).",
        "",
        "**ST**: efeito total (S1 + interacoes envolvendo o parametro).",
        "",
        "**ST - S1**: peso das interacoes.",
        "",
    ]

    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod].copy()
        sub = sub.sort_values("ST", ascending=False)
        var = var_Y[cod]
        somaS1 = soma_S1[cod]
        linhas.append(f"### Cenario {cod}")
        linhas.append("")
        linhas.append(f"Var[Y] = {var:.4e}   |   soma(S1) = {somaS1:.3f}   "
                      f"|   interacoes residuais = {1 - somaS1:+.3f}")
        linhas.append("")
        linhas.append("| Parametro | S1 | S1_conf | ST | ST_conf | ST - S1 |")
        linhas.append("|---|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            linhas.append(
                f"| {r['parametro']} | {r['S1']:+.3f} | {r['S1_conf']:.3f} | "
                f"{r['ST']:+.3f} | {r['ST_conf']:.3f} | {r['ST_menos_S1']:+.3f} |"
            )
        linhas.append("")

    linhas += [
        "## Comparacao com Spearman (MC v2)",
        "",
        "Spearman captura correlacao rank-a-rank (sinal + magnitude), enquanto "
        "Sobol decompoe variancia. Esperamos ordenamento similar mas magnitudes "
        "diferentes. Discrepancias grandes indicam comportamento nao-monotonico "
        "ou interacoes entre parametros.",
        "",
        "## Interpretacao",
        "",
    ]
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod].copy()
        top = sub.sort_values("ST", ascending=False).iloc[0]
        somaS1 = soma_S1[cod]
        aditividade = "quase aditivo" if somaS1 > 0.9 else (
            "com interacoes moderadas" if somaS1 > 0.7 else "fortemente interativo"
        )
        linhas.append(
            f"- **Cenario {cod}**: parametro dominante = {top['parametro']} "
            f"(ST = {top['ST']:.3f}); modelo {aditividade} (soma S1 = {somaS1:.3f})."
        )

    caminho = out / "relatorio_sobol.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatorio salvo: {caminho}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(N: int = 512, seed: int = 42) -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== SOBOL ===  N_base = {N}   k = {K}   seed = {seed}")
    print(f"Total de avaliacoes por cenario: {N * (K + 2)}  "
          f"(Saltelli, first-order only)")

    X, problem = gerar_amostras_sobol(N, seed=seed)
    print(f"Matriz de amostras: {X.shape}  (linhas x parametros)")

    df_X = pd.DataFrame(X, columns=PARAMS)
    df_X.to_csv(OUT_DIR / "sobol_amostras.csv", index=False)

    Y_por_cenario = {}
    Si_por_cenario = {}
    var_por_cenario = {}
    somaS1_por_cenario = {}
    print("\n--- Avaliando modelo ---")
    t0 = time.time()
    for cod in ["A", "B", "C"]:
        Y = avaliar_cenario(cod, X)
        Y_por_cenario[cod] = Y
        var_por_cenario[cod] = float(np.var(Y, ddof=1))
        print(f"  [{cod}] mean(Y) = {Y.mean():.4f}   std(Y) = {Y.std():.4f}   "
              f"var(Y) = {var_por_cenario[cod]:.4e}")
    print(f"Tempo total de avaliacao: {time.time() - t0:.1f}s")

    pd.DataFrame(Y_por_cenario).to_csv(OUT_DIR / "sobol_c_ex.csv", index=False)

    print("\n--- Analise Sobol ---")
    for cod in ["A", "B", "C"]:
        Si = analisar_sobol(problem, Y_por_cenario[cod], seed=seed)
        Si_por_cenario[cod] = Si
        somaS1_por_cenario[cod] = float(np.sum(Si["S1"]))
        print(f"  [{cod}] soma(S1) = {somaS1_por_cenario[cod]:.3f}")

    df = consolidar_indices(Si_por_cenario)
    df.to_csv(OUT_DIR / "sobol_indices.csv", index=False)
    print(f"\nIndices salvos: {OUT_DIR / 'sobol_indices.csv'}")

    print("\n--- Tabela resumo ---")
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod].sort_values("ST", ascending=False)
        print(f"\nCenario {cod} (ordenado por ST):")
        print(sub[["parametro", "S1", "ST", "ST_menos_S1"]].round(3)
              .to_string(index=False))

    plotar_barras_sobol(df, OUT_DIR)
    plotar_comparacao_spearman(df, OUT_DIR)
    gerar_relatorio(df, somaS1_por_cenario, var_por_cenario, N,
                    X.shape[0], OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=512,
                    help="Tamanho base N para Saltelli (default 512). "
                         "Total de avaliacoes = N*(k+2) = N*7.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(N=args.N, seed=args.seed)
