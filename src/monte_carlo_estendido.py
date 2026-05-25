"""
monte_carlo_estendido.py - MC com incerteza meteorologica, de demanda
                            e economica (re-despacho a cada iteracao).

Motivacao: o `monte_carlo.py` (v2) varia apenas os 5 parametros economicos e
mantem o despacho fixo. Isso ignora duas fontes importantes de incerteza:
  (a) VARIABILIDADE INTERANUAL da meteorologia (ano "claro" vs "nublado",
       padroes de chuva, sazonalidade atipica).
  (b) VARIABILIDADE DA DEMANDA (crescimento, comportamento, picos atipicos).

Este modulo amostra, a cada iteracao:
  - tmy_seed           inteiro aleatorio       -> regenera TMY horario
  - demanda_seed       inteiro aleatorio       -> regenera perfis A/B/C
  - escala_ghi         Normal(1.00, 0.05)      -> escala magnitude GHI anual
                       clip [0.85, 1.15]          (capta choques climaticos)
  - escala_demanda     Normal(1.00, 0.10)      -> escala consumo anual
                       clip [0.70, 1.30]          (capta crescimento/retrabalho)
  - [5 parametros economicos da v2, inalterados]

Custo: ~0.12 s/iteracao/cenario. N=500 -> ~3 min. N=2000 -> ~12 min.

Saidas em outputs/monte_carlo_estendido/:
  mc_estendido_resultados.csv        N x 3 cenarios
  relatorio_mc_estendido.md          estatisticas + comparacao com v2
  fig_histograma_comparativo.png     v2 vs estendido
  fig_tornado_completo.png           todas as 9 RVs
  fig_decomposicao_variancia.png     contribuicao de cada grupo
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

# Reusa distribuicoes economicas e dimensionamentos otimos de monte_carlo.py
from monte_carlo import (DIMENSIONAMENTOS_OTIMOS, DISTRIBUICOES,
                          amostrar_parametros, THRESHOLDS)
from plot_style import CORES_CEN, aplicar_estilo


OUT_DIR = _BASE / "outputs" / "monte_carlo_estendido"


# ---------------------------------------------------------------------------
# Distribuicoes meteo+demanda (adicionais as 5 economicas)
# ---------------------------------------------------------------------------
DIST_METEO_DEMANDA = {
    "escala_ghi": {
        "tipo": "normal_clip",
        "args": (1.00, 0.05, 0.85, 1.15),  # (mu, sigma, lo, hi)
        "unidade": "fator",
        "fonte": "NASA/NREL: CV GHI interanual Amazonia ~5%; 3-sigma cobre El Nino/La Nina",
    },
    "escala_demanda": {
        "tipo": "normal_clip",
        "args": (1.00, 0.10, 0.70, 1.30),
        "unidade": "fator",
        "fonte": "EPE/ANEEL: CV consumo comercial/residencial 8-12%/ano",
    },
}

TODAS_DIST = {**DIST_METEO_DEMANDA, **DISTRIBUICOES}


def _normal_clip(rng, mu, sigma, lo, hi, n):
    return np.clip(rng.normal(mu, sigma, size=n), lo, hi)


def amostrar_estendido(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Amostra as 9 variaveis aleatorias (2 meteo/demanda + 5 econ + 2 seeds)."""
    df = amostrar_parametros(rng, n)  # 5 economicas
    df["escala_ghi"] = _normal_clip(rng, *DIST_METEO_DEMANDA["escala_ghi"]["args"],
                                     n=n)
    df["escala_demanda"] = _normal_clip(rng,
                                         *DIST_METEO_DEMANDA["escala_demanda"]["args"],
                                         n=n)
    # Seeds aleatorios para TMY e demanda (varia a "realizacao" do perfil)
    df["tmy_seed"] = rng.integers(0, 10_000, size=n)
    df["demanda_seed"] = rng.integers(0, 10_000, size=n)
    return df


# ---------------------------------------------------------------------------
# Construcao de modelos otimos (copia de monte_carlo.py)
# ---------------------------------------------------------------------------
def construir_modelos_otimos(cen_codigo: str):
    from fontes_renovaveis import ModeloHidrocinetica
    dims = DIMENSIONAMENTOS_OTIMOS[cen_codigo]
    fv_kwp, bat_kwh, eol_kw, permite_dsl = dims[:4]
    hid_kw = dims[4] if len(dims) > 4 else 0.0
    fv = ModeloFotovoltaico(pot_instalada_kWp=fv_kwp)
    eolica = ModeloEolico(pot_nominal_kW=max(eol_kw, 0.01))
    bateria = ModeloBateria(capacidade_kWh=max(bat_kwh, 0.01))
    diesel = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=218.4)
    hidro = ModeloHidrocinetica(pot_nominal_kW=max(hid_kw, 0.01))
    return fv, eolica, bateria, diesel, permite_dsl, hidro


def montar_config_otima(cen_codigo: str) -> ConfiguracaoSistema:
    dims = DIMENSIONAMENTOS_OTIMOS[cen_codigo]
    fv_kwp, bat_kwh, eol_kw, permite_dsl = dims[:4]
    hid_kw = dims[4] if len(dims) > 4 else 0.0
    cfg = ConfiguracaoSistema(
        codigo=f"MCE-{cen_codigo}",
        nome=f"MCE otimo {cen_codigo}",
        familia=0, cor_familia="#888888",
        fontes={"fv": fv_kwp > 0, "bateria": bat_kwh > 0,
                "eolica": eol_kw > 0, "diesel": bool(permite_dsl),
                "hidro": hid_kw > 0},
        descricao="MC estendido",
    )
    POR_CODIGO[cfg.codigo] = cfg
    POR_NOME.setdefault(cfg.nome, cfg)
    return cfg


# ---------------------------------------------------------------------------
# Uma iteracao: re-gera meteo+cenarios, aplica escalas, despacha, analisa
# ---------------------------------------------------------------------------
def _aplicar_escalas(meteo: pd.DataFrame, cen, escala_ghi: float,
                      escala_demanda: float):
    """Retorna (meteo_escalado, cen_escalado)."""
    meteo2 = meteo.copy()
    meteo2["GHI_W_m2"] = meteo2["GHI_W_m2"].values * escala_ghi
    # Clona cenario mudando carga_kW_horaria
    from copy import copy
    cen2 = copy(cen)
    cen2.carga_kW_horaria = cen.carga_kW_horaria * escala_demanda
    return meteo2, cen2


def executar_mc_estendido(n_iteracoes: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amostras = amostrar_estendido(rng, n_iteracoes)
    linhas: List[Dict] = []

    # Pre-instancia modelos (nao dependem de meteo/demanda)
    modelos = {}
    configs = {}
    for cod in ["A", "B", "C"]:
        modelos[cod] = construir_modelos_otimos(cod)
        configs[cod] = montar_config_otima(cod)

    t0 = time.time()
    for i in range(n_iteracoes):
        amo = amostras.iloc[i]
        # Re-gera meteo e cenarios com seeds amostrados
        meteo = gerar_tmy_manaus(seed=int(amo["tmy_seed"]))
        cens = construir_cenarios(seed=int(amo["demanda_seed"]))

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
            fv, eolica, bateria, diesel, _, hidro = modelos[cod]
            cfg = configs[cod]
            cen_base = cens[cod]
            meteo_e, cen_e = _aplicar_escalas(
                meteo, cen_base,
                escala_ghi=float(amo["escala_ghi"]),
                escala_demanda=float(amo["escala_demanda"])
            )
            r = simular_despacho(cfg, cen_e, meteo_e, fv, eolica, bateria, diesel,
                                  hidro=hidro)
            a = analisar_sistema(r, cen_e, fv, eolica, bateria, diesel, params,
                                  hidro=hidro)

            linhas.append({
                "cenario": cod,
                "iter": i,
                # inputs
                **{k: float(amo[k]) for k in DISTRIBUICOES},
                "escala_ghi": float(amo["escala_ghi"]),
                "escala_demanda": float(amo["escala_demanda"]),
                "tmy_seed": int(amo["tmy_seed"]),
                "demanda_seed": int(amo["demanda_seed"]),
                # outputs
                "c_ex_R_kWh": a.custo_exergia_global_R_por_kWh,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "CAPEX_R": a.capex_total_R,
                "custo_anual_R": a.custo_anual_total_R,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                "confiab_%": a.indice_confiabilidade_pct,
            })

        if (i + 1) % max(n_iteracoes // 20, 1) == 0:
            dt = time.time() - t0
            eta = dt / (i + 1) * n_iteracoes - dt
            print(f"  [{i+1:4d}/{n_iteracoes}]  {dt:6.1f}s  ETA {eta:6.1f}s")

    print(f"\nTempo total: {time.time() - t0:.1f}s")
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Analises
# ---------------------------------------------------------------------------
def estatisticas_por_cenario(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]["c_ex_R_kWh"]
        linhas.append({
            "cenario": cod, "n": len(sub),
            "media": sub.mean(), "std": sub.std(),
            "P10": sub.quantile(0.10), "P50": sub.quantile(0.50),
            "P90": sub.quantile(0.90),
            "IC95_low": sub.quantile(0.025),
            "IC95_high": sub.quantile(0.975),
            "coef_var_%": 100.0 * sub.std() / sub.mean(),
        })
    return pd.DataFrame(linhas)


def correlacoes_spearman(df: pd.DataFrame) -> pd.DataFrame:
    """Correlacao de cada uma das 7 RVs continuas com c_ex."""
    params_continuos = list(DISTRIBUICOES.keys()) + ["escala_ghi", "escala_demanda"]
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]
        for p in params_continuos:
            r = sub[p].corr(sub["c_ex_R_kWh"], method="spearman")
            linhas.append({"cenario": cod, "parametro": p, "rho": r})
    return pd.DataFrame(linhas)


def analise_risco(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]["c_ex_R_kWh"]
        for nome_thr, val in THRESHOLDS[cod].items():
            prob = 100.0 * (sub > val).mean()
            linhas.append({"cenario": cod, "threshold": nome_thr,
                            "valor_R_kWh": val, "P_excedencia_%": prob})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_comparativo_v2(df_est: pd.DataFrame, path_v2_csv: Path,
                           out: Path) -> None:
    """Histograma comparativo: MC economico (v2) vs estendido."""
    if not path_v2_csv.exists():
        print(f"[warn] v2 CSV nao encontrado em {path_v2_csv}; pulando comparativo")
        return
    df_v2 = pd.read_csv(path_v2_csv)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        s_v2 = df_v2[df_v2["cenario"] == cod]["c_ex_R_kWh"]
        s_est = df_est[df_est["cenario"] == cod]["c_ex_R_kWh"]
        ax.hist(s_v2, bins=40, alpha=0.55, color="#1f77b4",
                edgecolor="black", linewidth=0.3,
                label=f"v2 economico (N={len(s_v2)})", density=True)
        ax.hist(s_est, bins=40, alpha=0.55, color=CORES_CEN[cod],
                edgecolor="black", linewidth=0.3,
                label=f"estendido (N={len(s_est)})", density=True)
        ax.axvline(s_v2.median(), color="#1f77b4", linestyle="--", linewidth=1.2)
        ax.axvline(s_est.median(), color=CORES_CEN[cod], linestyle="--", linewidth=1.2)
        ax.set_title(f"Cenario {cod}")
        ax.set_xlabel(r"$c_{ex}$ (R\$/kWh)")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Densidade")
    fig.suptitle(r"Comparativo MC v2 (economico) vs MC estendido (meteo+demanda+econ)")
    fig.tight_layout()
    caminho = out / "fig_histograma_comparativo.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_tornado_completo(corr: pd.DataFrame, out: Path) -> None:
    """Tornado com as 7 RVs continuas (escalas + economicos)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharex=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub = corr[corr["cenario"] == cod].copy()
        sub["abs_rho"] = sub["rho"].abs()
        sub = sub.sort_values("abs_rho", ascending=True)
        cores = ["#d9534f" if v > 0 else "#5bc0de" for v in sub["rho"]]
        ax.barh(sub["parametro"], sub["rho"], color=cores,
                edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(r"$\rho$ (Spearman)")
        ax.set_title(f"Cenario {cod}")
        ax.grid(True, axis="x", alpha=0.3)
    fig.suptitle("Tornado estendido - correlacao Spearman (7 parametros) vs c_ex")
    fig.tight_layout()
    caminho = out / "fig_tornado_completo.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_decomposicao_variancia(df_est: pd.DataFrame, path_v2_csv: Path,
                                    out: Path) -> None:
    """Compara CV(c_ex) do MC v2 vs estendido.

    Interpreta diferenca como contribuicao da incerteza meteo+demanda.
    """
    if not path_v2_csv.exists():
        return
    df_v2 = pd.read_csv(path_v2_csv)
    linhas = []
    for cod in ["A", "B", "C"]:
        cv_v2 = 100.0 * df_v2[df_v2["cenario"] == cod]["c_ex_R_kWh"].std() / \
                df_v2[df_v2["cenario"] == cod]["c_ex_R_kWh"].mean()
        cv_est = 100.0 * df_est[df_est["cenario"] == cod]["c_ex_R_kWh"].std() / \
                 df_est[df_est["cenario"] == cod]["c_ex_R_kWh"].mean()
        linhas.append({"cenario": cod, "CV_v2": cv_v2, "CV_estendido": cv_est,
                        "delta_CV_pp": cv_est - cv_v2})

    dec = pd.DataFrame(linhas)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(dec))
    w = 0.35
    ax.bar(x - w/2, dec["CV_v2"], w, color="#1f77b4",
           label="v2 (so economico)", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, dec["CV_estendido"], w, color="#d62728",
           label="estendido (econ+meteo+demanda)", edgecolor="black", linewidth=0.5)
    for i, r in dec.iterrows():
        ax.text(i + w/2, r["CV_estendido"] + 0.3,
                f"+{r['delta_CV_pp']:.1f} pp",
                ha="center", fontsize=9, color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cenario {c}" for c in dec["cenario"]])
    ax.set_ylabel(r"CV($c_{ex}$) [%]")
    ax.set_title("Decomposicao da incerteza: economico vs meteo+demanda")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    caminho = out / "fig_decomposicao_variancia.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# Relatorio markdown
# ---------------------------------------------------------------------------
def gerar_relatorio(df: pd.DataFrame, stats: pd.DataFrame, corr: pd.DataFrame,
                     risco: pd.DataFrame, out: Path, n: int,
                     path_v2_csv: Path) -> None:
    linhas = [
        "# MC Estendido - incerteza meteorologica + demanda + economica",
        "",
        f"N iteracoes por cenario: **{n}**    |    Re-despacho a cada iteracao.",
        "",
        "## Variaveis amostradas",
        "",
        "| Parametro | Distribuicao | Faixa | Unidade | Fonte |",
        "|---|---|---|---|---|",
    ]
    for nome, spec in TODAS_DIST.items():
        args = spec["args"]
        if spec["tipo"] == "triangular":
            faixa = f"Triangular({args[0]}, {args[1]}, {args[2]})"
        elif spec["tipo"] == "uniform":
            faixa = f"Uniforme({args[0]}, {args[1]})"
        elif spec["tipo"] == "normal_clip":
            faixa = f"Normal({args[0]}, {args[1]}) clip [{args[2]}, {args[3]}]"
        else:
            faixa = spec["tipo"]
        linhas.append(
            f"| {nome} | {spec['tipo']} | {faixa} | {spec['unidade']} | {spec['fonte']} |"
        )
    linhas += [
        "| tmy_seed | uniform_int | [0, 10000] | - | realizacao TMY |",
        "| demanda_seed | uniform_int | [0, 10000] | - | realizacao perfil demanda |",
    ]

    linhas += [
        "",
        "## Estatisticas do c_ex (R$/kWh)",
        "",
        "| Cenario | Media | Std | P10 | P50 | P90 | IC95% | CV (%) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for _, r in stats.iterrows():
        ic = f"[{r['IC95_low']:.3f}, {r['IC95_high']:.3f}]"
        linhas.append(
            f"| {r['cenario']} | {r['media']:.3f} | {r['std']:.3f} | "
            f"{r['P10']:.3f} | {r['P50']:.3f} | {r['P90']:.3f} | {ic} | "
            f"{r['coef_var_%']:.1f} |"
        )

    # Comparacao com v2 (economico apenas)
    if path_v2_csv.exists():
        df_v2 = pd.read_csv(path_v2_csv)
        linhas += [
            "",
            "## Comparacao com MC v2 (apenas economico)",
            "",
            "Diferenca da largura IC95% captura a contribuicao de meteo+demanda:",
            "",
            "| Cenario | IC95% v2 | IC95% estendido | dBanda (pp relativo) | dCV (pp) |",
            "|---|---|---|---:|---:|",
        ]
        for cod in ["A", "B", "C"]:
            s_v2 = df_v2[df_v2["cenario"] == cod]["c_ex_R_kWh"]
            s_est = df[df["cenario"] == cod]["c_ex_R_kWh"]
            lo_v2, hi_v2 = s_v2.quantile(0.025), s_v2.quantile(0.975)
            lo_e, hi_e = s_est.quantile(0.025), s_est.quantile(0.975)
            w_v2 = hi_v2 - lo_v2
            w_e = hi_e - lo_e
            delta_w = 100.0 * (w_e - w_v2) / w_v2
            cv_v2 = 100.0 * s_v2.std() / s_v2.mean()
            cv_e = 100.0 * s_est.std() / s_est.mean()
            linhas.append(
                f"| {cod} | [{lo_v2:.3f}, {hi_v2:.3f}] | "
                f"[{lo_e:.3f}, {hi_e:.3f}] | {delta_w:+.1f}% | "
                f"{cv_e - cv_v2:+.2f} |"
            )

    # Tornado (correlacoes)
    linhas += [
        "",
        "## Sensibilidade (Spearman rho vs c_ex)",
        "",
    ]
    for cod in ["A", "B", "C"]:
        sub = corr[corr["cenario"] == cod].copy()
        sub = sub.reindex(sub["rho"].abs().sort_values(ascending=False).index)
        linhas.append(f"### Cenario {cod}")
        linhas.append("")
        linhas.append("| Parametro | rho |")
        linhas.append("|---|---:|")
        for _, r in sub.iterrows():
            linhas.append(f"| {r['parametro']} | {r['rho']:+.3f} |")
        linhas.append("")

    # Risco
    linhas += [
        "## Analise de risco - P(c_ex > threshold)",
        "",
        "| Cenario | Threshold | Valor (R$/kWh) | P(c_ex > X) |",
        "|---|---|---:|---:|",
    ]
    for _, r in risco.iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['threshold']} | "
            f"{r['valor_R_kWh']:.3f} | {r['P_excedencia_%']:.2f}% |"
        )

    # Interpretacao
    linhas += [
        "",
        "## Interpretacao",
        "",
    ]
    for _, r in stats.iterrows():
        linhas.append(
            f"- **Cenario {r['cenario']}**: c_ex = {r['P50']:.3f} R$/kWh (P50), "
            f"IC95% = [{r['IC95_low']:.3f}, {r['IC95_high']:.3f}], "
            f"CV = {r['coef_var_%']:.1f}%."
        )
    linhas += [
        "",
        "Se a banda IC95% estendida e significativamente maior que a v2, a incerteza",
        "meteorologica+demanda e material e precisa ser reportada; se a diferenca",
        "for pequena (<5 pp de CV), os parametros economicos dominam e a simplificacao",
        "do MC v2 e justificavel.",
    ]

    caminho = out / "relatorio_mc_estendido.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatorio salvo: {caminho}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(n: int = 500, seed: int = 42) -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== MONTE CARLO ESTENDIDO ===  N = {n}   seed = {seed}")

    df = executar_mc_estendido(n, seed=seed)
    path_csv = OUT_DIR / "mc_estendido_resultados.csv"
    df.to_csv(path_csv, index=False)
    print(f"CSV salvo: {path_csv}  ({len(df)} linhas)")

    stats = estatisticas_por_cenario(df)
    corr = correlacoes_spearman(df)
    risco = analise_risco(df)

    print("\n--- Estatisticas ---")
    print(stats.round(3).to_string(index=False))
    print("\n--- Correlacao Spearman (7 variaveis) ---")
    for cod in ["A", "B", "C"]:
        sub = corr[corr["cenario"] == cod].copy()
        sub = sub.reindex(sub["rho"].abs().sort_values(ascending=False).index)
        print(f"Cenario {cod}:")
        print(sub[["parametro", "rho"]].to_string(index=False))
        print()
    print("--- Risco P(c_ex > threshold) ---")
    print(risco.round(3).to_string(index=False))

    path_v2_csv = _BASE / "outputs" / "monte_carlo" / "monte_carlo_resultados.csv"
    plotar_comparativo_v2(df, path_v2_csv, OUT_DIR)
    plotar_tornado_completo(corr, OUT_DIR)
    plotar_decomposicao_variancia(df, path_v2_csv, OUT_DIR)
    gerar_relatorio(df, stats, corr, risco, OUT_DIR, n, path_v2_csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500,
                    help="Numero de iteracoes (default 500).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(n=args.n, seed=args.seed)
