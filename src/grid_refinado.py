"""
grid_refinado.py - Refinamento do grid na vizinhanca do otimo LP.

Motivacao: o grid fatorial (grid_fatorial.py) usa passo grosso (2 kWp FV,
5 kWh BAT) para varrer o espaco inteiro. A Fase 3 (cross_validate.py) mostrou
que o otimo LP cai *entre* pontos do grid:
    A: LP = (7.63, 20.64)   grid viu (8, 15)
    B: LP = (1.56, 8.88)    grid viu (2, 10)
    C: LP = (5.73, 16.65)   grid viu (6, 15)

Este modulo varre uma vizinhanca fina centrada no LP:
    passo kWp_FV    : 1.0
    passo kWh_BAT   : 2.5
    +/- 2 passos em cada direcao
Topologia fixa FV+BAT (EOL=0, DSL=False), que e o otimo dos 3 metodos.

Saidas em outputs/grid_refinado/:
    grid_refinado_completo.csv      tabela (~25 configs x 3 cenarios)
    fig_heatmap_refinado_{A,B,C}.png heatmap de alta resolucao
    refinamento_markdown.md         comparativo coarse vs LP vs refinado

Interpretacao:
  - Se o refinado encontrar c_ex < coarse, confirma-se "quanto mais fino,
    mais perto do LP". Se diferenca < 5%, confirma-se "grid grosso ja captura
    o otimo dentro de tolerancia de engenharia".

CLI: python src/grid_refinado.py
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
from exergoeconomia import ParametrosExergoEconomicos
from grid_fatorial import ConfiguracaoGrid, simular_config_grid
from meteorologia import gerar_tmy_manaus
from configuracoes import POR_CODIGO, POR_NOME
from plot_style import aplicar_estilo


OUT_DIR = _BASE / "outputs" / "grid_refinado"


# ---------------------------------------------------------------------------
# Grids refinados por cenario (centrados no LP, passo 1 kWp / 2.5 kWh)
# ---------------------------------------------------------------------------
GRIDS_REFINADOS = {
    # cenario -> (lista kWp_FV, lista kWh_BAT)
    "A": ([6.0, 7.0, 8.0, 9.0, 10.0],
          [15.0, 17.5, 20.0, 22.5, 25.0]),
    "B": ([0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
          [5.0, 7.5, 10.0, 12.5, 15.0]),
    "C": ([4.0, 5.0, 6.0, 7.0, 8.0],
          [12.5, 15.0, 17.5, 20.0, 22.5]),
}

# Optima do LP (Fase 3) para comparacao
LP_OTIMOS = {
    "A": {"kWp_FV": 7.63, "kWh_BAT": 20.64, "c_ex": 0.648},
    "B": {"kWp_FV": 1.56, "kWh_BAT":  8.88, "c_ex": 1.079},
    "C": {"kWp_FV": 5.73, "kWh_BAT": 16.65, "c_ex": 0.677},
}

# Optima do grid grosso (Fase 2) para comparacao
GRID_COARSE_OTIMOS = {
    "A": {"kWp_FV": 8.0,  "kWh_BAT": 15.0, "c_ex": 0.551},
    "B": {"kWp_FV": 2.0,  "kWh_BAT": 10.0, "c_ex": 1.213},
    "C": {"kWp_FV": 6.0,  "kWh_BAT": 15.0, "c_ex": 0.639},
}


# ---------------------------------------------------------------------------
# Execucao
# ---------------------------------------------------------------------------
def gerar_configs_refinadas(cen_cod: str) -> List[ConfiguracaoGrid]:
    """Gera configs do grid refinado para um cenario. FV+BAT puro."""
    fv_levels, bat_levels = GRIDS_REFINADOS[cen_cod]
    configs: List[ConfiguracaoGrid] = []
    i = 1
    for fv in fv_levels:
        for bat in bat_levels:
            if fv <= 0 or bat <= 0:
                continue
            cfg = ConfiguracaoGrid(
                id=f"R{cen_cod}{i:02d}",
                kWp_FV=float(fv),
                kWh_BAT=float(bat),
                kW_EOL=0.0,
                permite_DSL=False,
                topologia="FV+BAT",
                grupo="renovavel_armazenado",
            )
            configs.append(cfg)
            cfg_sys = cfg.to_configuracao_sistema()
            POR_CODIGO[cfg_sys.codigo] = cfg_sys
            POR_NOME.setdefault(cfg_sys.nome, cfg_sys)
            i += 1
    return configs


def executar_grid_refinado(params: ParametrosExergoEconomicos) -> pd.DataFrame:
    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()

    total_sims = sum(len(gerar_configs_refinadas(c)) for c in ["A", "B", "C"])
    print(f"\n=== GRID REFINADO ===")
    print(f"Simulacoes totais: {total_sims}")
    print()

    linhas: List[Dict] = []
    t0 = time.time()
    cont = 0
    for cen_cod in ["A", "B", "C"]:
        cen = cenarios[cen_cod]
        configs = gerar_configs_refinadas(cen_cod)
        for cfg in configs:
            cont += 1
            r, a = simular_config_grid(cfg, cen, meteo, params)
            linhas.append({
                "cenario": cen_cod,
                "config_id": cfg.id,
                "kWp_FV": cfg.kWp_FV,
                "kWh_BAT": cfg.kWh_BAT,
                "c_ex_R_kWh": a.custo_exergia_global_R_por_kWh,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "confiabilidade_%": a.indice_confiabilidade_pct,
                "deficit_kWh_ano": a.deficit_anual_kWh,
                "CAPEX_R": a.capex_total_R,
                "custo_anual_R": a.custo_anual_total_R,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
            })
            if cont % 10 == 0:
                dt = time.time() - t0
                eta = dt / cont * (total_sims - cont)
                print(f"  [{cont:3d}/{total_sims}]  {dt:5.1f}s  ETA {eta:5.1f}s")

    print(f"\nTempo total: {time.time() - t0:.1f}s")
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Identificacao de otimos
# ---------------------------------------------------------------------------
def identificar_otimos(df: pd.DataFrame, confiab_min: float = 95.0) -> pd.DataFrame:
    """Melhor config viavel por cenario (c_ex minimo, confiab >= limiar)."""
    linhas = []
    for cen_cod in ["A", "B", "C"]:
        sub = df[(df["cenario"] == cen_cod)
                 & (df["confiabilidade_%"] >= confiab_min)].copy()
        if sub.empty:
            continue
        best = sub.loc[sub["c_ex_R_kWh"].idxmin()]
        linhas.append({
            "cenario": cen_cod,
            "config_id": best["config_id"],
            "kWp_FV": best["kWp_FV"],
            "kWh_BAT": best["kWh_BAT"],
            "c_ex_R_kWh": best["c_ex_R_kWh"],
            "confiabilidade_%": best["confiabilidade_%"],
            "LCOE_R_kWh": best["LCOE_R_kWh"],
            "CAPEX_R": best["CAPEX_R"],
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_heatmap_refinado(df: pd.DataFrame, out: Path,
                             confiab_min: float = 95.0) -> None:
    for cen_cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cen_cod]
        if sub.empty:
            continue
        piv_cex = sub.pivot_table(index="kWh_BAT", columns="kWp_FV",
                                   values="c_ex_R_kWh", aggfunc="min")
        piv_conf = sub.pivot_table(index="kWh_BAT", columns="kWp_FV",
                                    values="confiabilidade_%", aggfunc="max")
        piv_cex = piv_cex.sort_index(ascending=False)
        piv_conf = piv_conf.reindex(piv_cex.index)[piv_cex.columns]

        viavel = (piv_conf >= confiab_min).values
        cex_viavel = np.where(viavel, piv_cex.values, np.nan)

        fig, ax = plt.subplots(figsize=(8.5, 6))
        cmap = plt.get_cmap("viridis_r").copy()
        cmap.set_bad(color="#dddddd")
        im = ax.imshow(cex_viavel, aspect="auto", cmap=cmap, origin="upper")

        ax.set_xticks(range(len(piv_cex.columns)))
        ax.set_xticklabels([f"{v:.1f}" for v in piv_cex.columns])
        ax.set_yticks(range(len(piv_cex.index)))
        ax.set_yticklabels([f"{v:.1f}" for v in piv_cex.index])
        ax.set_xlabel("kWp_FV")
        ax.set_ylabel("kWh_BAT")
        ax.set_title(
            f"Grid refinado $c_{{ex}}$ [R\\$/kWh] - Cenario {cen_cod}\n"
            f"(passo 1.0 kWp / 2.5 kWh, centrado no LP)"
        )
        plt.colorbar(im, ax=ax, label=r"$c_{ex}$ (R\$/kWh)")

        for i in range(piv_cex.shape[0]):
            for j in range(piv_cex.shape[1]):
                cex = piv_cex.iloc[i, j]
                conf = piv_conf.iloc[i, j]
                if pd.isna(cex) or pd.isna(conf):
                    continue
                if conf >= confiab_min:
                    ax.text(j, i, f"{cex:.2f}\n{conf:.0f}%",
                            ha="center", va="center",
                            color="white", fontsize=8, linespacing=1.1)
                else:
                    ax.text(j, i, f"{conf:.0f}%",
                            ha="center", va="center",
                            color="#555555", fontsize=8)

        # Marca otimo LP (estrela) e otimo refinado (quadrado)
        lp = LP_OTIMOS[cen_cod]
        # Mapeia (kWp_FV, kWh_BAT) -> indices (col, row) da pivot
        xs = list(piv_cex.columns)
        ys = list(piv_cex.index)
        # LP aproximado pelo vizinho mais proximo do grid refinado
        lp_col = float(np.argmin([abs(lp["kWp_FV"] - c) for c in xs]))
        lp_row = float(np.argmin([abs(lp["kWh_BAT"] - r) for r in ys]))
        ax.plot(lp_col, lp_row, marker="*", markersize=22,
                markerfacecolor="gold", markeredgecolor="black",
                linewidth=1.5, zorder=6,
                label=f"LP ({lp['kWp_FV']:.1f}, {lp['kWh_BAT']:.1f})")

        # Otimo refinado
        ref_best = sub[sub["confiabilidade_%"] >= confiab_min].copy()
        if not ref_best.empty:
            b = ref_best.loc[ref_best["c_ex_R_kWh"].idxmin()]
            b_col = xs.index(b["kWp_FV"])
            b_row = ys.index(b["kWh_BAT"])
            ax.plot(b_col, b_row, marker="s", markersize=18,
                    markerfacecolor="none", markeredgecolor="red",
                    linewidth=2.5, zorder=7,
                    label=f"Refinado ({b['kWp_FV']:.1f}, {b['kWh_BAT']:.1f})")

        ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
        fig.tight_layout()
        caminho = out / f"fig_heatmap_refinado_{cen_cod}.png"
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# Relatorio markdown
# ---------------------------------------------------------------------------
def gerar_relatorio(df: pd.DataFrame, otimos: pd.DataFrame, out: Path) -> None:
    linhas = [
        "# Refinamento do grid na vizinhanca do otimo",
        "",
        "Comparativo entre **3 metodos de dimensionamento**:",
        "- **Grid grosso** (Fase 2): passo 2 kWp / 5 kWh, varredura global.",
        "- **LP continuo** (Fase 2/3): otimizacao exata em kWp/kWh reais.",
        "- **Grid refinado** (este modulo): passo 1 kWp / 2.5 kWh, centrado no LP.",
        "",
        "## Otimos por metodo",
        "",
        "| Cenario | Metodo | FV (kWp) | BAT (kWh) | c_ex (R$/kWh) | dc_ex vs LP (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cen_cod in ["A", "B", "C"]:
        lp = LP_OTIMOS[cen_cod]
        coarse = GRID_COARSE_OTIMOS[cen_cod]
        ref = otimos[otimos["cenario"] == cen_cod]
        # Grid grosso
        delta_coarse = 100.0 * (coarse["c_ex"] - lp["c_ex"]) / lp["c_ex"]
        linhas.append(
            f"| {cen_cod} | coarse (2/5) | {coarse['kWp_FV']:.1f} | "
            f"{coarse['kWh_BAT']:.1f} | {coarse['c_ex']:.3f} | "
            f"{delta_coarse:+.1f}% |"
        )
        # LP
        linhas.append(
            f"| {cen_cod} | LP | {lp['kWp_FV']:.2f} | {lp['kWh_BAT']:.2f} | "
            f"{lp['c_ex']:.3f} | - |"
        )
        # Refinado
        if not ref.empty:
            r = ref.iloc[0]
            delta_ref = 100.0 * (r["c_ex_R_kWh"] - lp["c_ex"]) / lp["c_ex"]
            linhas.append(
                f"| {cen_cod} | refinado (1/2.5) | {r['kWp_FV']:.1f} | "
                f"{r['kWh_BAT']:.1f} | {r['c_ex_R_kWh']:.3f} | "
                f"{delta_ref:+.1f}% |"
            )

    linhas += [
        "",
        "## Distancia geometrica entre metodos",
        "",
    ]
    for cen_cod in ["A", "B", "C"]:
        lp = LP_OTIMOS[cen_cod]
        coarse = GRID_COARSE_OTIMOS[cen_cod]
        ref = otimos[otimos["cenario"] == cen_cod]
        if ref.empty:
            continue
        r = ref.iloc[0]
        dfv_coarse = abs(lp["kWp_FV"] - coarse["kWp_FV"])
        dbat_coarse = abs(lp["kWh_BAT"] - coarse["kWh_BAT"])
        dfv_ref = abs(lp["kWp_FV"] - r["kWp_FV"])
        dbat_ref = abs(lp["kWh_BAT"] - r["kWh_BAT"])
        linhas.append(
            f"- **{cen_cod}**: coarse vs LP dFV = {dfv_coarse:.2f} kWp, "
            f"dBAT = {dbat_coarse:.2f} kWh  ·  "
            f"refinado vs LP dFV = {dfv_ref:.2f} kWp, "
            f"dBAT = {dbat_ref:.2f} kWh"
        )

    linhas += [
        "",
        "## Interpretacao",
        "",
        "Se `dc_ex vs LP` do refinado ficar em modulo < `dc_ex` do coarse, o refino",
        "esta capturando o otimo LP melhor que a varredura global.",
        "Quando todos os tres metodos convergem dentro de +/-2%, a discretizacao do",
        "grid ja e suficiente para a precisao de engenharia exigida no projeto.",
        "",
        "## Tabela completa do grid refinado",
        "",
        "| Cenario | FV (kWp) | BAT (kWh) | c_ex (R$/kWh) | LCOE (R$/kWh) | Confiab (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.sort_values(["cenario", "kWp_FV", "kWh_BAT"]).iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['kWp_FV']:.1f} | {r['kWh_BAT']:.1f} | "
            f"{r['c_ex_R_kWh']:.3f} | {r['LCOE_R_kWh']:.3f} | "
            f"{r['confiabilidade_%']:.1f} |"
        )

    caminho = out / "refinamento_markdown.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatorio salvo: {caminho}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    params = ParametrosExergoEconomicos(vida_projeto_anos=15)
    df = executar_grid_refinado(params)
    path_csv = OUT_DIR / "grid_refinado_completo.csv"
    df.to_csv(path_csv, index=False)
    print(f"CSV salvo: {path_csv}")

    otimos = identificar_otimos(df)
    print("\n--- Otimos refinados ---")
    print(otimos.round(3).to_string(index=False))

    plotar_heatmap_refinado(df, OUT_DIR)
    gerar_relatorio(df, otimos, OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    main()
