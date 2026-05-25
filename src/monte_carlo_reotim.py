"""
monte_carlo_reotim.py - MC com re-otimizacao do dimensionamento por iteracao.

Motivacao: em `monte_carlo.py` o dimensionamento e FIXO (otimo da Fase 2/3).
Isso responde "quanto custa o otimo determinstico em cada futuro paramtrico?",
mas nao responde "o otimo muda quando os parametros mudam?".

Este modulo:
  1. Amostra 5 parametros economicos (mesmas distribuicoes da v2).
  2. Para cada iteracao, chama `otimizar_cenario` (LP) para recomputar
     (kWp_FV, kWh_BAT, kW_EOL) otimos com os parametros amostrados.
  3. Analisa:
      - DISTRIBUICAO DO DIMENSIONAMENTO: histograma FV/BAT
      - ROBUSTEZ DA TOPOLOGIA: %iteracoes com FV>0, BAT>0, EOL>0, DSL>0
      - CORRELACAO parametro -> dimensionamento (novo tornado)
      - c_ex: banda com re-otim sempre menor que v2 (envelope inferior)

Custo: ~10 ms por LP -> 2000 iter x 3 cen = 60 s.

Saidas em outputs/monte_carlo_reotim/:
  mc_reotim_resultados.csv              iteracoes + dimensionamento otimo
  relatorio_mc_reotim.md                estatisticas + robustez
  fig_scatter_dimensionamento.png       (kWp_FV, kWh_BAT) colorido por c_ex
  fig_histogramas_dimensionamento.png   distribuicoes marginais
  fig_banda_reotim_vs_fixo.png          comparativo c_ex com/sem re-otim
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

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_BASE = _SCRIPT_DIR.parent

from cenarios import construir_cenarios
from configuracoes import POR_CODIGO, POR_NOME, ConfiguracaoSistema
from despacho import simular_despacho
from exergoeconomia import ParametrosExergoEconomicos, analisar_sistema
from fontes_renovaveis import (ModeloBateria, ModeloEolico, ModeloFotovoltaico,
                                ModeloGeradorDiesel)
from meteorologia import gerar_tmy_manaus
from otimizacao import otimizar_cenario

from monte_carlo import DISTRIBUICOES, amostrar_parametros
from plot_style import CORES_CEN, aplicar_estilo


OUT_DIR = _BASE / "outputs" / "monte_carlo_reotim"


# ---------------------------------------------------------------------------
# Execucao
# ---------------------------------------------------------------------------
def _cfg_sys(cod: str, fv: float, bat: float, eol: float,
              dsl: bool, hid: float = 0.0) -> ConfiguracaoSistema:
    """Constroi ConfiguracaoSistema ad-hoc e registra no catalogo."""
    cfg = ConfiguracaoSistema(
        codigo=f"RO-{cod}",
        nome=f"reotim {cod}",
        familia=0, cor_familia="#888888",
        fontes={"fv": fv > 0.001, "bateria": bat > 0.001,
                "eolica": eol > 0.001, "diesel": dsl,
                "hidro": hid > 0.001},
        descricao="MC reotim",
    )
    POR_CODIGO[cfg.codigo] = cfg
    POR_NOME.setdefault(cfg.nome, cfg)
    return cfg


def executar_reotim(n_iteracoes: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cens = construir_cenarios()
    meteo = gerar_tmy_manaus()
    amostras = amostrar_parametros(rng, n_iteracoes)

    linhas: List[Dict] = []
    t0 = time.time()
    for i in range(n_iteracoes):
        amo = amostras.iloc[i]
        # Usa modo_rio_negro como base (consistente com pipeline principal).
        params = ParametrosExergoEconomicos.modo_rio_negro(
            taxa_desconto_real=float(amo["taxa_desconto_real"]),
            vida_projeto_anos=15,
            capex_fv_R_Wp=float(amo["capex_fv_R_Wp"]),
            capex_bateria_R_kWh=float(amo["capex_bateria_R_kWh"]),
            preco_diesel_R_L=float(amo["preco_diesel_R_L"]),
            custo_CO2_R_ton=float(amo["custo_CO2_R_ton"]),
        )
        for cod in ["A", "B", "C"]:
            r = otimizar_cenario(cens[cod], meteo, params,
                                  horizonte_anos=15,
                                  permitir_eolica=True)

            # POS-LP: despacho horario + analise exergoeconomica para
            # obter c_ex apples-to-apples com o MC v2 (metrica do
            # analisar_sistema, nao a do LP agregado).
            fv_kwp = max(r.kWp_FV, 0.001)
            bat_kwh = max(r.kWh_BAT, 0.001)
            eol_kw = max(r.kW_EOL, 0.001)
            hid_kw = max(getattr(r, 'kW_HID', 0.0), 0.001)
            permite_dsl = r.E_diesel_kWh > 1.0

            from fontes_renovaveis import ModeloHidrocinetica
            fv_mod = ModeloFotovoltaico(pot_instalada_kWp=fv_kwp)
            eol_mod = ModeloEolico(pot_nominal_kW=eol_kw,
                                    altura_hub_m=cens[cod].altura_hub_eolico_m)
            bat_mod = ModeloBateria(capacidade_kWh=bat_kwh)
            dsl_mod = ModeloGeradorDiesel(
                pot_nominal_kW=max(cens[cod].pico_kW * 1.5, 3.0),
                BSFC_g_kWh=218.4,
            )
            hid_mod = ModeloHidrocinetica(pot_nominal_kW=hid_kw)
            cfg = _cfg_sys(cod, fv_kwp, bat_kwh,
                            r.kW_EOL if r.kW_EOL > 0.001 else 0.0,
                            permite_dsl,
                            hid=getattr(r, 'kW_HID', 0.0))
            rd = simular_despacho(cfg, cens[cod], meteo, fv_mod,
                                   eol_mod, bat_mod, dsl_mod, hidro=hid_mod)
            a = analisar_sistema(rd, cens[cod], fv_mod, eol_mod,
                                  bat_mod, dsl_mod, params, hidro=hid_mod)

            linhas.append({
                "cenario": cod,
                "iter": i,
                **{k: float(amo[k]) for k in DISTRIBUICOES},
                "kWp_FV_otimo": r.kWp_FV,
                "kWh_BAT_otimo": r.kWh_BAT,
                "kW_EOL_otimo": max(r.kW_EOL, 0.0),
                "E_diesel_kWh": r.E_diesel_kWh,
                "fracao_renov_lp": r.fracao_renovavel_lp,
                "CAPEX_R": r.CAPEX_otimo_R,
                "custo_anual_R": r.custo_anual_otimo_R,
                # c_ex do LP (agregado) e pos-LP (por despacho) -> este ultimo
                # e o comparavel com monte_carlo.py v2
                "c_ex_LP_R_kWh": r.c_ex_implicito_R_kWh,
                "c_ex_R_kWh": a.custo_exergia_global_R_por_kWh,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "confiab_%": a.indice_confiabilidade_pct,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                "status": r.status,
                "config_eq": r.config_equivalente,
            })
        if (i + 1) % max(n_iteracoes // 20, 1) == 0:
            dt = time.time() - t0
            eta = dt / (i + 1) * n_iteracoes - dt
            print(f"  [{i+1:5d}/{n_iteracoes}]  {dt:5.1f}s  ETA {eta:5.1f}s")

    print(f"\nTempo total: {time.time() - t0:.1f}s")
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Analises
# ---------------------------------------------------------------------------
def estatisticas_dim_e_cex(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]
        linhas.append({
            "cenario": cod,
            "n": len(sub),
            "FV_P50": sub["kWp_FV_otimo"].quantile(0.50),
            "FV_P10": sub["kWp_FV_otimo"].quantile(0.10),
            "FV_P90": sub["kWp_FV_otimo"].quantile(0.90),
            "BAT_P50": sub["kWh_BAT_otimo"].quantile(0.50),
            "BAT_P10": sub["kWh_BAT_otimo"].quantile(0.10),
            "BAT_P90": sub["kWh_BAT_otimo"].quantile(0.90),
            "EOL_P50": sub["kW_EOL_otimo"].quantile(0.50),
            "EOL_P90": sub["kW_EOL_otimo"].quantile(0.90),
            "cex_P50": sub["c_ex_R_kWh"].quantile(0.50),
            "cex_P10": sub["c_ex_R_kWh"].quantile(0.10),
            "cex_P90": sub["c_ex_R_kWh"].quantile(0.90),
            "cex_IC95_low": sub["c_ex_R_kWh"].quantile(0.025),
            "cex_IC95_high": sub["c_ex_R_kWh"].quantile(0.975),
            "cex_CV_%": 100.0 * sub["c_ex_R_kWh"].std() / sub["c_ex_R_kWh"].mean(),
        })
    return pd.DataFrame(linhas)


def robustez_topologica(df: pd.DataFrame, tol: float = 1e-3) -> pd.DataFrame:
    """% de iteracoes em que cada fonte eh ativa."""
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]
        n = len(sub)
        linhas.append({
            "cenario": cod,
            "n": n,
            "p_FV_ativo_%": 100.0 * (sub["kWp_FV_otimo"] > tol).mean(),
            "p_BAT_ativo_%": 100.0 * (sub["kWh_BAT_otimo"] > tol).mean(),
            "p_EOL_ativo_%": 100.0 * (sub["kW_EOL_otimo"] > tol).mean(),
            "p_DSL_ativo_%": 100.0 * (sub["E_diesel_kWh"] > 1.0).mean(),
        })
    return pd.DataFrame(linhas)


def correlacao_param_dim(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman entre cada parametro economico e cada variavel de dim."""
    saidas = ["kWp_FV_otimo", "kWh_BAT_otimo", "kW_EOL_otimo", "c_ex_R_kWh"]
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]
        for p in DISTRIBUICOES.keys():
            for y in saidas:
                rho = sub[p].corr(sub[y], method="spearman")
                linhas.append({"cenario": cod, "parametro": p,
                                "saida": y, "rho": rho})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_scatter_dimensionamento(df: pd.DataFrame, out: Path) -> None:
    """(FV x BAT) colorido por c_ex, um painel por cenario."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub = df[df["cenario"] == cod]
        sc = ax.scatter(sub["kWp_FV_otimo"], sub["kWh_BAT_otimo"],
                        c=sub["c_ex_R_kWh"], cmap="viridis_r",
                        s=14, alpha=0.55, edgecolors="none")
        ax.set_xlabel("kWp_FV otimo")
        ax.set_ylabel("kWh_BAT otimo")
        ax.set_title(f"Cenario {cod}")
        ax.grid(True, alpha=0.3)
        plt.colorbar(sc, ax=ax, label=r"$c_{ex}$")

        # Marca P50
        fv50 = sub["kWp_FV_otimo"].quantile(0.5)
        bat50 = sub["kWh_BAT_otimo"].quantile(0.5)
        ax.plot(fv50, bat50, marker="*", markersize=20,
                markerfacecolor="gold", markeredgecolor="black",
                linewidth=1.2, label=f"P50 ({fv50:.1f}, {bat50:.1f})")
        ax.legend(loc="upper right", fontsize=9)

    fig.suptitle("Distribuicao do dimensionamento otimo (MC com re-otim)")
    fig.tight_layout()
    caminho = out / "fig_scatter_dimensionamento.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_histogramas_dim(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for j, cod in enumerate(["A", "B", "C"]):
        sub = df[df["cenario"] == cod]
        # Linha 0: FV
        ax = axes[0, j]
        ax.hist(sub["kWp_FV_otimo"], bins=30, color=CORES_CEN[cod],
                alpha=0.75, edgecolor="black", linewidth=0.3)
        ax.axvline(sub["kWp_FV_otimo"].median(), color="black",
                   linestyle="--", linewidth=1.0,
                   label=f"P50={sub['kWp_FV_otimo'].median():.2f}")
        ax.set_title(f"Cenario {cod} - FV (kWp)")
        ax.legend(fontsize=8)
        # Linha 1: BAT
        ax = axes[1, j]
        ax.hist(sub["kWh_BAT_otimo"], bins=30, color=CORES_CEN[cod],
                alpha=0.75, edgecolor="black", linewidth=0.3)
        ax.axvline(sub["kWh_BAT_otimo"].median(), color="black",
                   linestyle="--", linewidth=1.0,
                   label=f"P50={sub['kWh_BAT_otimo'].median():.2f}")
        ax.set_title(f"Cenario {cod} - BAT (kWh)")
        ax.legend(fontsize=8)
    fig.suptitle("Distribuicao marginal do dimensionamento otimo")
    fig.tight_layout()
    caminho = out / "fig_histogramas_dimensionamento.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_banda_reotim_vs_fixo(df_reotim: pd.DataFrame, path_v2_csv: Path,
                                  out: Path) -> None:
    """Comparativo IC95%: re-otim (envelope inferior) vs v2 (fixo)."""
    if not path_v2_csv.exists():
        return
    df_v2 = pd.read_csv(path_v2_csv)
    linhas = []
    for cod in ["A", "B", "C"]:
        for label, d in [("v2 fixo", df_v2), ("reotim", df_reotim)]:
            s = d[d["cenario"] == cod]["c_ex_R_kWh"]
            linhas.append({
                "cenario": cod, "metodo": label,
                "P10": s.quantile(0.10),
                "P50": s.quantile(0.50),
                "P90": s.quantile(0.90),
                "IC_lo": s.quantile(0.025),
                "IC_hi": s.quantile(0.975),
            })
    bands = pd.DataFrame(linhas)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_pos = {"A": 0, "B": 1, "C": 2}
    offsets = {"v2 fixo": -0.15, "reotim": +0.15}
    cores = {"v2 fixo": "#1f77b4", "reotim": "#d62728"}
    for _, r in bands.iterrows():
        xx = x_pos[r["cenario"]] + offsets[r["metodo"]]
        ax.vlines(xx, r["IC_lo"], r["IC_hi"], color=cores[r["metodo"]],
                  linewidth=6, alpha=0.5)
        ax.vlines(xx, r["P10"], r["P90"], color=cores[r["metodo"]],
                  linewidth=16, alpha=0.85)
        ax.plot(xx, r["P50"], "o", color="black", markersize=6,
                markerfacecolor="white", markeredgewidth=1.5)
    ax.set_xticks(list(x_pos.values()))
    ax.set_xticklabels([f"Cenario {c}" for c in x_pos.keys()])
    ax.set_ylabel(r"$c_{ex}$ (R\$/kWh)")
    ax.set_title("Bandas c_ex: MC v2 (dim. fixo) vs MC reotim (re-otimiza por iter)")
    # Legenda custom
    from matplotlib.patches import Patch
    legenda = [Patch(color=cores["v2 fixo"], label="v2 fixo (IC95%)"),
               Patch(color=cores["reotim"], label="reotim (IC95%)")]
    ax.legend(handles=legenda, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    caminho = out / "fig_banda_reotim_vs_fixo.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# Relatorio
# ---------------------------------------------------------------------------
def gerar_relatorio(df: pd.DataFrame, stats: pd.DataFrame, robu: pd.DataFrame,
                     corr: pd.DataFrame, out: Path, n: int,
                     path_v2_csv: Path) -> None:
    linhas = [
        "# MC com re-otimizacao do dimensionamento",
        "",
        f"N iteracoes por cenario: **{n}**    |    Otimizacao LP a cada iteracao.",
        "",
        "## Dimensionamento otimo (percentis por cenario)",
        "",
        "| Cenario | FV P10 | FV P50 | FV P90 | BAT P10 | BAT P50 | BAT P90 | EOL P90 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in stats.iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['FV_P10']:.2f} | {r['FV_P50']:.2f} | "
            f"{r['FV_P90']:.2f} | {r['BAT_P10']:.2f} | {r['BAT_P50']:.2f} | "
            f"{r['BAT_P90']:.2f} | {r['EOL_P90']:.2f} |"
        )

    linhas += [
        "",
        "## c_ex com re-otimizacao (envelope inferior da incerteza)",
        "",
        "| Cenario | P10 | P50 | P90 | IC95% | CV (%) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for _, r in stats.iterrows():
        ic = f"[{r['cex_IC95_low']:.3f}, {r['cex_IC95_high']:.3f}]"
        linhas.append(
            f"| {r['cenario']} | {r['cex_P10']:.3f} | {r['cex_P50']:.3f} | "
            f"{r['cex_P90']:.3f} | {ic} | {r['cex_CV_%']:.1f} |"
        )

    linhas += [
        "",
        "## Robustez topologica",
        "",
        "Percentual de iteracoes em que cada fonte esta ativa no otimo:",
        "",
        "| Cenario | FV | BAT | EOL | DSL |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in robu.iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['p_FV_ativo_%']:.1f}% | "
            f"{r['p_BAT_ativo_%']:.1f}% | {r['p_EOL_ativo_%']:.1f}% | "
            f"{r['p_DSL_ativo_%']:.1f}% |"
        )

    # Comparativo com v2
    if path_v2_csv.exists():
        df_v2 = pd.read_csv(path_v2_csv)
        linhas += [
            "",
            "## Comparativo: re-otim vs v2 (dimensionamento fixo)",
            "",
            "Com re-otim, a cada iteracao o projeto se ajusta ao melhor dim. para o",
            "vetor de parametros amostrado -> limite INFERIOR do c_ex esperado.",
            "",
            "| Cenario | P50 v2 | P50 reotim | Poupanca (%) | IC95% v2 | IC95% reotim |",
            "|---|---:|---:|---:|---|---|",
        ]
        for cod in ["A", "B", "C"]:
            s_v2 = df_v2[df_v2["cenario"] == cod]["c_ex_R_kWh"]
            s_re = df[df["cenario"] == cod]["c_ex_R_kWh"]
            poup = 100.0 * (s_v2.quantile(0.5) - s_re.quantile(0.5)) / s_v2.quantile(0.5)
            linhas.append(
                f"| {cod} | {s_v2.quantile(0.5):.3f} | {s_re.quantile(0.5):.3f} | "
                f"{poup:+.1f}% | [{s_v2.quantile(0.025):.3f}, "
                f"{s_v2.quantile(0.975):.3f}] | "
                f"[{s_re.quantile(0.025):.3f}, {s_re.quantile(0.975):.3f}] |"
            )

    # Correlacoes parametro -> FV e parametro -> BAT
    linhas += [
        "",
        "## Como os parametros deslocam o otimo (Spearman)",
        "",
        "Sinal: positivo = aumentar parametro aumenta a grandeza.",
        "",
    ]
    for cod in ["A", "B", "C"]:
        linhas.append(f"### Cenario {cod}")
        linhas.append("")
        linhas.append("| Parametro | -> FV | -> BAT | -> EOL | -> c_ex |")
        linhas.append("|---|---:|---:|---:|---:|")
        for p in DISTRIBUICOES.keys():
            sub = corr[(corr["cenario"] == cod) & (corr["parametro"] == p)]
            def get(y):
                v = sub[sub["saida"] == y]["rho"].values
                return v[0] if len(v) else float("nan")
            linhas.append(
                f"| {p} | {get('kWp_FV_otimo'):+.3f} | "
                f"{get('kWh_BAT_otimo'):+.3f} | {get('kW_EOL_otimo'):+.3f} | "
                f"{get('c_ex_R_kWh'):+.3f} |"
            )
        linhas.append("")

    linhas += [
        "## Interpretacao",
        "",
        "- **Robustez topologica alta (FV e BAT proximos de 100%)** indica que a",
        "  escolha \"FV+BAT sem diesel\" e a solucao dominante em ~todo o espaco",
        "  paramtrico amostrado -> decisao de engenharia solida.",
        "- **c_ex P50 re-otim <= c_ex P50 v2** confirma teorema basico: projeto",
        "  otimizado para cada futuro sempre domina projeto otimizado para o",
        "  nominal.",
        "- **CV(c_ex) re-otim < CV(c_ex) v2** indica que a re-otimizacao atenua",
        "  a incerteza. A diferenca quantifica a perda por nao poder re-projetar",
        "  apos saber os precos finais (valor da opcao real de adiar o sizing).",
    ]

    caminho = out / "relatorio_mc_reotim.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatorio salvo: {caminho}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(n: int = 1000, seed: int = 42) -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== MONTE CARLO REOTIM ===  N = {n}   seed = {seed}")

    df = executar_reotim(n, seed=seed)
    path_csv = OUT_DIR / "mc_reotim_resultados.csv"
    df.to_csv(path_csv, index=False)
    print(f"CSV salvo: {path_csv}")

    stats = estatisticas_dim_e_cex(df)
    robu = robustez_topologica(df)
    corr = correlacao_param_dim(df)

    print("\n--- Dimensionamento (percentis) ---")
    print(stats[["cenario", "FV_P10", "FV_P50", "FV_P90",
                 "BAT_P10", "BAT_P50", "BAT_P90", "EOL_P90"]].round(2).to_string(index=False))
    print("\n--- c_ex (percentis) ---")
    print(stats[["cenario", "cex_P10", "cex_P50", "cex_P90",
                 "cex_IC95_low", "cex_IC95_high", "cex_CV_%"]].round(3).to_string(index=False))
    print("\n--- Robustez topologica ---")
    print(robu.round(2).to_string(index=False))

    plotar_scatter_dimensionamento(df, OUT_DIR)
    plotar_histogramas_dim(df, OUT_DIR)
    path_v2_csv = _BASE / "outputs" / "monte_carlo" / "monte_carlo_resultados.csv"
    plotar_banda_reotim_vs_fixo(df, path_v2_csv, OUT_DIR)
    gerar_relatorio(df, stats, robu, corr, OUT_DIR, n, path_v2_csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000,
                    help="Numero de iteracoes (default 1000).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(n=args.n, seed=args.seed)
