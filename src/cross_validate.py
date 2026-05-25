"""
cross_validate.py - Triangulacao metodologica entre as tres abordagens.

Compara, para cada cenario:
  (1) Enumeracao nominal  : melhor das 15 configs canonicas (C1..C14) com
      dimensionamento engenheirado (FV=15 kWp fixo, BAT=3.5 kWh, EOL=1 kW).
      Fonte: outputs/tabelas/tabela_exergoeconomica_comparativa.csv
  (2) Otimizacao LP       : dimensionamento continuo via pulp (C15).
      Fonte: outputs/tabelas/tabela_otimizacao.csv
  (3) Grid fatorial       : 307 pontos no espaco discreto de dimensionamento,
      filtro confiab >= 95%.
      Fonte: outputs/grid/grid_fatorial_completo.csv

Saidas em outputs/cross_validate/:
  triangulacao_resultados.csv   tabela comparativa 3 metodos x 3 cenarios
  triangulacao_markdown.md      versao markdown para TCC
  fig_triangulacao_FV_BAT.png   scatter com os 9 pontos anotados

Interpretacao:
  - CONVERGENCIA DE TOPOLOGIA: todos os 3 metodos escolhem FV+BAT, sem EOL.
  - CONVERGENCIA DE DIMENSIONAMENTO: LP e grid dentro do passo (2 kWp / 5 kWh).
  - CONVERGENCIA DE CUSTO: c_ex do grid dentro de +/-15% do LP.
  - LACUNA DAS CONFIGS NOMINAIS: C6 tem FV=15 superdimensionado, gera c_ex
    3-4x maior, mostrando que catalogos de engenharia nao substituem otimizacao.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
_BASE = _SCRIPT_DIR.parent

from plot_style import CORES_CEN, aplicar_estilo

PATH_NOMINAL = _BASE / "outputs" / "tabelas" / "tabela_exergoeconomica_comparativa.csv"
PATH_LP      = _BASE / "outputs" / "tabelas" / "tabela_otimizacao.csv"
PATH_GRID    = _BASE / "outputs" / "grid" / "grid_fatorial_completo.csv"
PATH_PERCENT = _BASE / "outputs" / "tabelas" / "percentuais_todas_configs.csv"

OUT_DIR = _BASE / "outputs" / "cross_validate"
CONFIAB_MIN = 95.0
MARCADORES_METODO = {
    "nominal_15": "^",  # triangulo
    "LP":         "o",  # circulo
    "grid":       "s",  # quadrado
}


def _melhor_nominal(df_nom: pd.DataFrame, df_pct: pd.DataFrame,
                    cen: str) -> Dict:
    """Melhor entre as 30 configs nominais (C1..C14, C16..C31; exclui C15
    que e o LP) com confiab >= 95%.

    Busca kWp_FV, kWh_BAT, kW_EOL na tabela percentuais_todas_configs (tem o
    dimensionamento real da config canonica) + metricas secundarias.
    """
    cand = df_nom[(df_nom["cenario"] == cen)
                  & (df_nom["codigo_config"] != "C15")
                  & (df_nom["confiabilidade_pct"] >= CONFIAB_MIN)]
    if cand.empty:
        return {}
    best = cand.sort_values("c_ex_global_R_kWh").iloc[0]
    cod = best["codigo_config"]
    dims = df_pct[(df_pct["cenario"] == cen) & (df_pct["codigo_config"] == cod)].iloc[0]
    E_carga = float(dims["E_carga_kWh_ano"])
    # frac_renov consistente com LP: confiab - share_Diesel (capeado em 100%).
    frac_renov = float(dims["confiabilidade_%"]) - float(dims["share_Diesel_%"])
    frac_renov = max(0.0, min(100.0, frac_renov))
    # tabela_exergoeconomica tem LCOE? inspecao mostrou apenas c_ex. Usa custo_ano via VPL/horizonte aprox.
    # Recuperamos custo anual pela via indireta: custo_anual = c_ex * E_entregue ~ c_ex * E_carga * confiab.
    custo_anual_est = float(best["c_ex_global_R_kWh"]) * E_carga * (float(best["confiabilidade_pct"]) / 100.0)
    return {
        "metodo": "nominal_15",
        "cenario": cen,
        "rotulo": f"{cod}",
        "kWp_FV": float(dims["kWp_FV"]),
        "kWh_BAT": float(dims["kWh_BAT_instalado"]),
        "kW_EOL": float(dims["kW_EOL"]),
        "c_ex_R_kWh": float(best["c_ex_global_R_kWh"]),
        "LCOE_R_kWh": float(best["c_ex_global_R_kWh"]),   # aprox: tabela nominal so tem c_ex
        "confiabilidade_%": float(best["confiabilidade_pct"]),
        "CO2_ton_ano": float("nan"),   # nao registrado na tabela comparativa
        "frac_renov_%": frac_renov,
        "CAPEX_R": float("nan"),       # nao registrado na tabela comparativa
        "custo_anual_R": custo_anual_est,
    }


def _melhor_lp(df_lp: pd.DataFrame, cen: str) -> Dict:
    r = df_lp[df_lp["cenario"] == cen].iloc[0]
    return {
        "metodo": "LP",
        "cenario": cen,
        "rotulo": "C15-LP",
        "kWp_FV": float(r["kWp_FV_otimo"]),
        "kWh_BAT": float(r["kWh_BAT_otimo"]),
        "kW_EOL": float(r["kW_EOL_otimo"]),
        "c_ex_R_kWh": float(r["c_ex_pos_otimo_R_kWh"]),
        "LCOE_R_kWh": float(r["LCOE_pos_otimo_R_kWh"]),
        "confiabilidade_%": float(r["confiabilidade_pct"]),
        "CO2_ton_ano": float(r["CO2_ton_ano"]),
        "frac_renov_%": 100.0 * float(r["fracao_renovavel_real"]),
        "CAPEX_R": float(r["CAPEX_R"]),
        "custo_anual_R": float(r["custo_anual_LP_R"]),
    }


def _melhor_grid(df_grid: pd.DataFrame, cen: str) -> Dict:
    sub = df_grid[(df_grid["cenario"] == cen)
                  & (df_grid["confiabilidade_%"] >= CONFIAB_MIN)]
    best = sub.sort_values("c_ex_R_kWh").iloc[0]
    # frac_renov consistente com LP: carga atendida menos a parte diesel.
    # (shares brutas incluem energia para bateria; usamos confiab - share_DSL
    #  para ficar limitado a 100% e comparavel com LP).
    frac_renov = float(best["confiabilidade_%"]) - float(best["share_Diesel_%"])
    frac_renov = max(0.0, min(100.0, frac_renov))
    return {
        "metodo": "grid",
        "cenario": cen,
        "rotulo": best["config_id"],
        "kWp_FV": float(best["kWp_FV"]),
        "kWh_BAT": float(best["kWh_BAT"]),
        "kW_EOL": float(best["kW_EOL"]),
        "c_ex_R_kWh": float(best["c_ex_R_kWh"]),
        "LCOE_R_kWh": float(best["LCOE_R_kWh"]),
        "confiabilidade_%": float(best["confiabilidade_%"]),
        "CO2_ton_ano": float(best["CO2_ton_ano"]),
        "frac_renov_%": frac_renov,
        "CAPEX_R": float(best["CAPEX_R"]),
        "custo_anual_R": float(best["custo_anual_R"]),
    }


def construir_tabela(df_nom, df_pct, df_lp, df_grid) -> pd.DataFrame:
    linhas: List[Dict] = []
    for cen in ["A", "B", "C"]:
        for func in (_melhor_nominal, _melhor_lp, _melhor_grid):
            if func is _melhor_nominal:
                d = func(df_nom, df_pct, cen)
            elif func is _melhor_lp:
                d = func(df_lp, cen)
            else:
                d = func(df_grid, cen)
            if d:
                linhas.append(d)
    return pd.DataFrame(linhas)


def tabela_markdown(df: pd.DataFrame) -> str:
    """Gera tabela markdown comparativa agrupada por cenario."""
    def _fmt(v, fmt):
        try:
            import math
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return "-"
            return fmt.format(v)
        except Exception:
            return "-"

    linhas = [
        "# Triangulacao metodologica",
        "",
        "## Dimensionamento e c_ex por metodo",
        "",
        "| Cenario | Metodo | Config | FV (kWp) | BAT (kWh) | EOL (kW) | c_ex (R$/kWh) | Confiab (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['metodo']} | {r['rotulo']} | "
            f"{r['kWp_FV']:.2f} | {r['kWh_BAT']:.2f} | {r['kW_EOL']:.2f} | "
            f"{r['c_ex_R_kWh']:.3f} | {r['confiabilidade_%']:.1f} |"
        )

    linhas += [
        "",
        "## Metricas secundarias (LCOE, ambiental, economico)",
        "",
        "| Cenario | Metodo | LCOE (R$/kWh) | Frac renov (%) | CO2 (ton/ano) | CAPEX (kR$) | Custo anual (kR$) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        capex = r.get("CAPEX_R")
        custo_an = r.get("custo_anual_R")
        capex_k = (capex / 1000.0) if pd.notna(capex) else float("nan")
        custo_k = (custo_an / 1000.0) if pd.notna(custo_an) else float("nan")
        linhas.append(
            f"| {r['cenario']} | {r['metodo']} | "
            f"{_fmt(r.get('LCOE_R_kWh'), '{:.3f}')} | "
            f"{_fmt(r.get('frac_renov_%'), '{:.1f}')} | "
            f"{_fmt(r.get('CO2_ton_ano'), '{:.2f}')} | "
            f"{_fmt(capex_k, '{:.1f}')} | "
            f"{_fmt(custo_k, '{:.1f}')} |"
        )

    # Seccao de convergencia
    linhas += ["", "## Convergencia LP x Grid (dentro do passo discreto)", ""]
    for cen in ["A", "B", "C"]:
        sub = df[df["cenario"] == cen]
        lp = sub[sub["metodo"] == "LP"].iloc[0]
        gr = sub[sub["metodo"] == "grid"].iloc[0]
        d_fv = abs(gr["kWp_FV"] - lp["kWp_FV"])
        d_bat = abs(gr["kWh_BAT"] - lp["kWh_BAT"])
        d_cex = 100 * (gr["c_ex_R_kWh"] - lp["c_ex_R_kWh"]) / lp["c_ex_R_kWh"]
        linhas.append(
            f"- **{cen}**: dFV = {d_fv:.2f} kWp  ·  dBAT = {d_bat:.2f} kWh  ·  "
            f"dc_ex = {d_cex:+.1f}%"
        )

    # Seccao de lacuna nominais
    linhas += ["", "## Penalidade das configs nominais (dimensionamento arbitrario)", ""]
    for cen in ["A", "B", "C"]:
        sub = df[df["cenario"] == cen]
        nom = sub[sub["metodo"] == "nominal_15"].iloc[0]
        lp = sub[sub["metodo"] == "LP"].iloc[0]
        razao = nom["c_ex_R_kWh"] / lp["c_ex_R_kWh"]
        linhas.append(
            f"- **{cen}**: melhor nominal ({nom['rotulo']}, FV={nom['kWp_FV']:.1f} kWp, "
            f"BAT={nom['kWh_BAT']:.1f} kWh) custa {razao:.2f}x o c_ex otimizado "
            f"({lp['c_ex_R_kWh']:.3f} -> {nom['c_ex_R_kWh']:.3f} R$/kWh)."
        )

    return "\n".join(linhas) + "\n"


def plotar_triangulacao(df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))

    for _, r in df.iterrows():
        cor = CORES_CEN[r["cenario"]]
        marc = MARCADORES_METODO[r["metodo"]]
        ax.scatter(r["kWp_FV"], r["kWh_BAT"], s=180, marker=marc,
                   color=cor, edgecolor="black", linewidth=1.2,
                   zorder=3, alpha=0.9)
        ax.annotate(
            f"{r['rotulo']}\nc_ex={r['c_ex_R_kWh']:.2f}",
            xy=(r["kWp_FV"], r["kWh_BAT"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=8.5, color="black",
        )

    # Linhas conectando os 3 metodos por cenario (triangulo)
    for cen, cor in CORES_CEN.items():
        sub = df[df["cenario"] == cen]
        if len(sub) == 3:
            # fecha o triangulo
            xs = sub["kWp_FV"].tolist() + [sub["kWp_FV"].iloc[0]]
            ys = sub["kWh_BAT"].tolist() + [sub["kWh_BAT"].iloc[0]]
            ax.plot(xs, ys, "--", color=cor, alpha=0.3, linewidth=1.0,
                    zorder=1)

    # Legenda cenarios
    handles_cen = [plt.scatter([], [], color=c, marker="o", s=100,
                                edgecolor="black", label=f"Cenario {k}")
                   for k, c in CORES_CEN.items()]
    leg1 = ax.legend(handles=handles_cen, title="Cenario",
                      loc="upper right", fontsize=9)
    ax.add_artist(leg1)

    # Legenda metodos
    handles_met = [plt.scatter([], [], color="#888", marker=m, s=100,
                                edgecolor="black", label=lab)
                   for lab, m in MARCADORES_METODO.items()]
    ax.legend(handles=handles_met, title="Metodo",
              loc="lower right", fontsize=9)

    ax.set_xlabel("kWp_FV instalado")
    ax.set_ylabel("kWh_BAT instalado")
    ax.set_title(
        "Triangulacao metodologica - FV x BAT otimo por metodo\n"
        "(triangulo tracejado: convergencia entre nominal, LP e grid)"
    )
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-1)
    ax.set_ylim(bottom=-1)
    fig.tight_layout()

    caminho = output_dir / "fig_triangulacao_FV_BAT.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_cex_barras(df: pd.DataFrame, output_dir: Path) -> None:
    """Barras comparativas c_ex por metodo e cenario."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    metodos = ["nominal_15", "LP", "grid"]
    cenarios_cod = ["A", "B", "C"]
    largura = 0.26
    x = np.arange(len(cenarios_cod))

    cores_met = {"nominal_15": "#d9534f", "LP": "#5bc0de", "grid": "#5cb85c"}

    for i, m in enumerate(metodos):
        vals = []
        for c in cenarios_cod:
            sub = df[(df["cenario"] == c) & (df["metodo"] == m)]
            vals.append(sub["c_ex_R_kWh"].iloc[0] if not sub.empty else 0.0)
        bars = ax.bar(x + (i - 1) * largura, vals, largura,
                       label=m, color=cores_met[m], edgecolor="black")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03,
                    f"{v:.2f}", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cenario {c}" for c in cenarios_cod])
    ax.set_ylabel(r"$c_{ex}$ global (R\$/kWh)")
    ax.set_title("Comparativo do custo exergetico por metodo")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    caminho = output_dir / "fig_cex_por_metodo.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def main() -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    faltas = [p for p in [PATH_NOMINAL, PATH_LP, PATH_GRID, PATH_PERCENT]
              if not p.exists()]
    if faltas:
        print("ERRO: arquivos ausentes:")
        for f in faltas:
            print(f"  {f}")
        return

    df_nom  = pd.read_csv(PATH_NOMINAL)
    df_lp   = pd.read_csv(PATH_LP)
    df_grid = pd.read_csv(PATH_GRID)
    df_pct  = pd.read_csv(PATH_PERCENT)

    df = construir_tabela(df_nom, df_pct, df_lp, df_grid)

    # Salva CSV
    path_csv = OUT_DIR / "triangulacao_resultados.csv"
    df.to_csv(path_csv, index=False)
    print(f"CSV salvo: {path_csv}")

    # Markdown
    md = tabela_markdown(df)
    path_md = OUT_DIR / "triangulacao_markdown.md"
    path_md.write_text(md, encoding="utf-8")
    print(f"Markdown salvo: {path_md}")

    # Figuras
    plotar_triangulacao(df, OUT_DIR)
    plotar_cex_barras(df, OUT_DIR)

    # Resumo em stdout (evita caracteres unicode p/ compat Windows cp1252)
    print("\n" + "=" * 70)
    print("TRIANGULACAO METODOLOGICA")
    print("=" * 70)
    print(df.to_string(index=False))
    print(f"\n(detalhes: {path_md})")


if __name__ == "__main__":
    main()
