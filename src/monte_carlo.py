"""
monte_carlo.py - Analise de incerteza parametrica (Monte Carlo).

Objetivo: transformar c_ex pontual ("0.65 R$/kWh no cenario A") em banda
probabilistica ("c_ex in [0.45, 0.95] com 95% de confianca") ao amostrar
as principais incertezas economicas e ambientais do modelo SPECO.

Metodologia
-----------
Para cada cenario A/B/C:
  1. Fixa o dimensionamento OTIMO encontrado pelo grid fatorial (Fase 2/3)
     - cenario A: FV=8 kWp, BAT=15 kWh
     - cenario B: FV=2 kWp, BAT=10 kWh
     - cenario C: FV=6 kWp, BAT=15 kWh
  2. Simula o despacho horario UMA UNICA VEZ (o despacho nao depende de
     precos, apenas do hardware e do TMY). Isto evita 8760 x N iteracoes.
  3. Em cada uma das N iteracoes:
      (a) Amostra o vetor de parametros economicos aleatorio.
      (b) Constroi ParametrosExergoEconomicos modificado.
      (c) Chama analisar_sistema(r, ..., params) e coleta c_ex, LCOE, CO2.
  4. Computa estatisticas (P10, P50, P90), intervalos de 95%, e correlacoes
     de Spearman entre cada parametro e c_ex (tornado chart).

Variaveis aleatorias e distribuicoes (versao 2 - parametrizada com dados reais)
-------------------------------------------------------------------------------
  preco_diesel_R_L      Triangular(6.00, 9.00, 13.00) R$/L
                        Fonte: ANP Sintese Semanal 2024-2026 (medio BR
                        ~6.12-6.25 R$/L). Moda 9.0 R$/L reflete premio
                        logistico 30-80% tipico de operacoes fluviais
                        amazonicas; cauda superior 13 R$/L cobre choques
                        (2022 pos-Ucrania, cambio, sazonalidade ribeirinha).

  capex_fv_R_Wp         Triangular(3.00, 3.90, 5.00) R$/Wp
                        Fonte: ABSOLAR/Greener Q4/2024 -> Norte residencial
                        2.60 R$/Wp terrestre. Ajuste off-grid/flutuante
                        (+30-50% por boias, ancoragem, PCS robusto) move
                        a moda para ~3.90. Upper 5.00 cobre sistemas
                        pequenos (<10 kWp) e premios de importacao.

  capex_bateria_R_kWh   Triangular(1000.0, 1400.0, 2200.0) R$/kWh
                        Fonte: BNEF Dec/2024 -> pack LFP global
                        81 USD/kWh (~R$450). Sistema instalado (BoS: PCS,
                        BMS, racks, instalacao) no Brasil: 1000-2200 R$/kWh
                        residencial/comercial 2024-2025. Moda 1400 R$/kWh.

  taxa_desconto_real    Uniforme(0.05, 0.12)
                        Fonte: BCB (Selic 14.75% a.a. mar/2026), IPCA
                        esperado 4.5% -> Selic real ex-ante ~9.8%. TMA de
                        longo prazo em projetos de infraestrutura
                        renovavel varia 6-10% real; faixa 5-12% cobre
                        cenarios macro otimista e de stress.

  custo_CO2_R_ton       Triangular(50.0, 200.0, 600.0) R$/ton
                        Fonte: mercado voluntario BR 2024-2025
                        (~US$4-15/ton = R$25-80) -> Lei 15.042/2024 cria
                        SBCE regulado (fase 1 2025, operacional 2027-28).
                        Upper 600 R$/ton refere benchmark EU ETS
                        (80-110 EUR/ton).

Saidas em outputs/monte_carlo/
-------------------------------
  monte_carlo_resultados.csv  todas as iteracoes (N x 3 cenarios)
  relatorio_mc.md             P10/P50/P90, IC95%, tornado por cenario
  fig_histograma_cex.png      distribuicao c_ex por cenario (3 paineis)
  fig_cdf_cex.png             CDF comparativa dos 3 cenarios
  fig_tornado.png             correlacao de Spearman parametro x c_ex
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
sys.path.insert(0, str(_SCRIPT_DIR))
_BASE = _SCRIPT_DIR.parent

from cenarios import construir_cenarios
from configuracoes import POR_CODIGO, POR_NOME, ConfiguracaoSistema
from despacho import simular_despacho
from exergoeconomia import (ParametrosExergoEconomicos, analisar_sistema)
from fontes_renovaveis import (ModeloBateria, ModeloEolico, ModeloFotovoltaico,
                                ModeloGeradorDiesel)
from meteorologia import gerar_tmy_manaus
from plot_style import CORES_CEN, aplicar_estilo


OUT_DIR = _BASE / "outputs" / "monte_carlo"


# ---------------------------------------------------------------------------
# Dimensionamentos otimos (da Fase 2/3)
# ---------------------------------------------------------------------------
DIMENSIONAMENTOS_OTIMOS = {
    # cenario -> (kWp_FV, kWh_BAT, kW_EOL, permite_DSL, kW_HID)
    # Valores arredondados dos otimos do MILP sazonal apos integracao
    # da hidrocinetica (Caminho C). Cen A e C escolhem HID; B mantem FV+BAT.
    "A": (5.5, 5.0, 0.0, False, 1.0),   # equiv C29 (HID+FV+BAT)
    "B": (1.6, 9.0, 0.0, False, 0.0),   # equiv C10 (FV+BAT) — pequeno demais p/ hidro
    "C": (4.0, 4.0, 0.0, False, 1.0),   # equiv C29 (HID+FV+BAT)
}


# ---------------------------------------------------------------------------
# Distribuicoes (documentadas no docstring)
# ---------------------------------------------------------------------------
def _triangular(rng: np.random.Generator, lo: float, mode: float,
                hi: float, n: int) -> np.ndarray:
    return rng.triangular(lo, mode, hi, size=n)


def _uniform(rng: np.random.Generator, lo: float, hi: float,
             n: int) -> np.ndarray:
    return rng.uniform(lo, hi, size=n)


DISTRIBUICOES = {
    "preco_diesel_R_L": {
        "tipo": "triangular",
        "args": (8.00, 11.00, 15.00),
        "unidade": "R$/L",
        "fonte": "ANP Sintese Semanal 2024-2026 + premio logistico fluvial "
                  "Rio Negro (mod 11 R$/L para flutuantes ribeirinhos).",
    },
    "capex_fv_R_Wp": {
        "tipo": "triangular",
        "args": (3.50, 5.00, 6.00),
        "unidade": "R$/Wp",
        "fonte": "ABSOLAR/Greener Q4/2024 Norte (2.60) + premio "
                  "floating+off-grid + estrutura flutuante (boia/ancoragem) "
                  "+ frete fluvial. Inclui bonus_PR=1.07 por resfriamento.",
    },
    "capex_bateria_R_kWh": {
        "tipo": "triangular",
        "args": (1150.0, 1725.0, 2530.0),
        "unidade": "R$/kWh",
        "fonte": "BNEF Dec/2024 pack LFP 81 USD/kWh + BoS residencial BR "
                  "+ premio logistico amazonico (+15%).",
    },
    "taxa_desconto_real": {
        "tipo": "uniform",
        "args": (0.05, 0.12),
        "unidade": "fracao",
        "fonte": "BCB Selic 14.75% mar/2026, IPCA ~4.5%; TMA infra-renovavel 6-10%",
    },
    "custo_CO2_R_ton": {
        "tipo": "triangular",
        "args": (50.0, 200.0, 600.0),
        "unidade": "R$/ton",
        "fonte": "Mercado voluntario BR 2024-2025 + SBCE regulado (Lei 15.042/2024)",
    },
}


def amostrar_parametros(rng: np.random.Generator,
                         n: int) -> pd.DataFrame:
    """Gera DataFrame n x len(params) com as amostras de cada variavel."""
    dados = {}
    for nome, spec in DISTRIBUICOES.items():
        tipo = spec["tipo"]
        args = spec["args"]
        if tipo == "triangular":
            dados[nome] = _triangular(rng, *args, n=n)
        elif tipo == "uniform":
            dados[nome] = _uniform(rng, *args, n=n)
        else:
            raise ValueError(f"Tipo desconhecido: {tipo}")
    return pd.DataFrame(dados)


# ---------------------------------------------------------------------------
# Construcao do sistema (fixa o dimensionamento otimo)
# ---------------------------------------------------------------------------
def _fator_consumo_medio_kW(consumo_anual_kWh: float) -> float:
    return consumo_anual_kWh / 8760.0


def construir_modelos_otimos(cen_codigo: str):
    """Instancia FV, EOL, BAT, DSL, HID com o dimensionamento otimo do MILP.

    bonus_PR=1.07 reflete resfriamento natural sobre agua (modo Rio Negro).

    Returns
    -------
    fv, eolica, bateria, diesel, permite_dsl, hidro
    """
    from fontes_renovaveis import ModeloHidrocinetica
    dims = DIMENSIONAMENTOS_OTIMOS[cen_codigo]
    fv_kwp, bat_kwh, eol_kw, permite_dsl = dims[:4]
    hid_kw = dims[4] if len(dims) > 4 else 0.0
    fv = ModeloFotovoltaico(pot_instalada_kWp=fv_kwp, bonus_PR=1.07)
    eolica = ModeloEolico(pot_nominal_kW=max(eol_kw, 0.01))
    bateria = ModeloBateria(capacidade_kWh=max(bat_kwh, 0.01))
    diesel = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=218.4)
    hidro = ModeloHidrocinetica(pot_nominal_kW=max(hid_kw, 0.01))
    return fv, eolica, bateria, diesel, permite_dsl, hidro


def montar_config_otima(cen_codigo: str) -> ConfiguracaoSistema:
    dims = DIMENSIONAMENTOS_OTIMOS[cen_codigo]
    fv_kwp, bat_kwh, eol_kw, permite_dsl = dims[:4]
    hid_kw = dims[4] if len(dims) > 4 else 0.0
    fontes = {
        "fv": fv_kwp > 0,
        "bateria": bat_kwh > 0,
        "eolica": eol_kw > 0,
        "diesel": bool(permite_dsl),
        "hidro": hid_kw > 0,
    }
    return ConfiguracaoSistema(
        codigo=f"MC-{cen_codigo}",
        nome=f"MC otimo {cen_codigo}",
        familia=0,
        cor_familia="#888888",
        fontes=fontes,
        descricao=f"MC otimo FV={fv_kwp} BAT={bat_kwh} HID={hid_kw}",
    )


# ---------------------------------------------------------------------------
# Execucao do Monte Carlo
# ---------------------------------------------------------------------------
def executar_mc(n_iteracoes: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    linhas: List[Dict] = []

    # Amostras comuns para os 3 cenarios (mesma seed) -> correlacao comparavel
    amostras = amostrar_parametros(rng, n_iteracoes)

    t0 = time.time()
    for cod in ["A", "B", "C"]:
        cen = cenarios[cod]
        fv, eolica, bateria, diesel, _, hidro = construir_modelos_otimos(cod)
        cfg = montar_config_otima(cod)
        # Registra no catalogo para get_config() encontrar durante analise
        POR_CODIGO[cfg.codigo] = cfg
        POR_NOME.setdefault(cfg.nome, cfg)

        # Simula despacho UMA vez (nao depende de precos)
        r = simular_despacho(cfg, cen, meteo, fv, eolica, bateria, diesel,
                              hidro=hidro)

        # Iteracoes MC: so re-analisa com parametros novos
        for i in range(n_iteracoes):
            amo = amostras.iloc[i]
            # Usa modo_rio_negro como base (consistente com main.py pipeline)
            # e sobrescreve so os parametros amostrados pelo MC. Sem isso, o
            # MC ignoraria o fator logistico amazonia (+15%) e a estrutura
            # flutuante (+0.40 R$/Wp).
            params = ParametrosExergoEconomicos.modo_rio_negro(
                taxa_desconto_real=float(amo["taxa_desconto_real"]),
                vida_projeto_anos=15,
                capex_fv_R_Wp=float(amo["capex_fv_R_Wp"]),
                capex_bateria_R_kWh=float(amo["capex_bateria_R_kWh"]),
                preco_diesel_R_L=float(amo["preco_diesel_R_L"]),
                custo_CO2_R_ton=float(amo["custo_CO2_R_ton"]),
            )
            a = analisar_sistema(r, cen, fv, eolica, bateria, diesel, params,
                                  hidro=hidro)

            linhas.append({
                "cenario": cod,
                "iter": i,
                **{k: float(amo[k]) for k in DISTRIBUICOES},
                "c_ex_R_kWh": a.custo_exergia_global_R_por_kWh,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "CAPEX_R": a.capex_total_R,
                "custo_anual_R": a.custo_anual_total_R,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                "confiab_%": a.indice_confiabilidade_pct,
            })

            if (i + 1) % max(n_iteracoes // 20, 1) == 0:
                dt = time.time() - t0
                eta = dt / ((i + 1) + n_iteracoes * (["A","B","C"].index(cod))) \
                      * (3 * n_iteracoes) - dt
                print(f"  [{cod}] {i+1:5d}/{n_iteracoes}   {dt:5.1f}s   ETA {eta:5.1f}s",
                      end="\r")

        print()

    print(f"Tempo total: {time.time() - t0:.1f}s")
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Estatisticas e relatorio
# ---------------------------------------------------------------------------
def estatisticas_por_cenario(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]["c_ex_R_kWh"]
        linhas.append({
            "cenario": cod,
            "n": len(sub),
            "media": sub.mean(),
            "std": sub.std(),
            "P10": sub.quantile(0.10),
            "P50": sub.quantile(0.50),
            "P90": sub.quantile(0.90),
            "IC95_low": sub.quantile(0.025),
            "IC95_high": sub.quantile(0.975),
            "coef_var_%": 100.0 * sub.std() / sub.mean(),
        })
    return pd.DataFrame(linhas)


# Thresholds para analise de risco (P(c_ex > X))
#   tarifa_rede  : c_ex da tarifa local (B3 comercial ou B1 residencial)
#   nominal_C6   : c_ex da melhor config nominal (dimensionamento engenheirado)
# Valores extraidos das Fases 1-3.
THRESHOLDS = {
    "A": {"tarifa_rede_B3": 1.00, "nominal_C6": 2.260},
    "B": {"tarifa_rede_B1": 1.10, "nominal_C6": 6.524},
    "C": {"tarifa_rede_B3": 1.00, "nominal_C6": 2.762},
}


def analise_risco(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula P(c_ex > X) para cada threshold de cada cenario."""
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]["c_ex_R_kWh"]
        for nome_thr, val in THRESHOLDS[cod].items():
            prob = 100.0 * (sub > val).mean()
            linhas.append({
                "cenario": cod,
                "threshold": nome_thr,
                "valor_R_kWh": val,
                "P_excedencia_%": prob,
            })
    return pd.DataFrame(linhas)


def analise_convergencia(df: pd.DataFrame,
                          Ns: List[int] = None) -> pd.DataFrame:
    """Estima P50 usando os primeiros N samples, para varios N.

    Ordem das iteracoes no DataFrame importa: como o RNG tem seed fixa, truncar
    'iter' <= N reproduz a cadeia inicial. Resultado estavel indica convergencia.
    """
    if Ns is None:
        Ns = [50, 100, 200, 500, 1000, 1500, 2000]
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod].sort_values("iter")
        for N in Ns:
            if N > len(sub):
                continue
            s = sub.head(N)["c_ex_R_kWh"]
            linhas.append({
                "cenario": cod,
                "N": N,
                "P50": s.quantile(0.50),
                "P10": s.quantile(0.10),
                "P90": s.quantile(0.90),
                "IC95_low": s.quantile(0.025),
                "IC95_high": s.quantile(0.975),
            })
    return pd.DataFrame(linhas)


def correlacoes_spearman(df: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation entre cada parametro e c_ex por cenario."""
    linhas = []
    for cod in ["A", "B", "C"]:
        sub = df[df["cenario"] == cod]
        for p in DISTRIBUICOES:
            r = sub[p].corr(sub["c_ex_R_kWh"], method="spearman")
            linhas.append({"cenario": cod, "parametro": p, "rho": r})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_histogramas(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub = df[df["cenario"] == cod]["c_ex_R_kWh"]
        ax.hist(sub, bins=40, color=CORES_CEN[cod], alpha=0.75,
                edgecolor="black", linewidth=0.3)
        ax.axvline(sub.median(), color="black", linestyle="--",
                   label=f"P50 = {sub.median():.3f}")
        ax.axvline(sub.quantile(0.10), color="gray", linestyle=":",
                   label=f"P10 = {sub.quantile(0.10):.3f}")
        ax.axvline(sub.quantile(0.90), color="gray", linestyle=":",
                   label=f"P90 = {sub.quantile(0.90):.3f}")
        ax.set_title(f"Cenario {cod}")
        ax.set_xlabel(r"$c_{ex}$ (R\$/kWh)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Frequencia")
    fig.suptitle(f"Distribuicao do c_ex - Monte Carlo (N = {len(df)//3})")
    fig.tight_layout()
    caminho = out / "fig_histograma_cex.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_cdf(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cod in ["A", "B", "C"]:
        sub = np.sort(df[df["cenario"] == cod]["c_ex_R_kWh"].values)
        y = np.arange(1, len(sub) + 1) / len(sub)
        ax.plot(sub, y, color=CORES_CEN[cod], linewidth=2.0,
                label=f"Cenario {cod}")
        ax.axhline(0.5, color="lightgray", linestyle=":", linewidth=0.8)
        ax.axhline(0.9, color="lightgray", linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"$c_{ex}$ (R\$/kWh)")
    ax.set_ylabel(r"$P(c_{ex} \leq x)$")
    ax.set_title("CDF do custo exergoeconomico - Monte Carlo")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    caminho = out / "fig_cdf_cex.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_convergencia(conv: pd.DataFrame, out: Path) -> None:
    """P10/P50/P90 vs N para verificar estabilizacao do estimador MC."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    for ax, cod in zip(axes, ["A", "B", "C"]):
        sub = conv[conv["cenario"] == cod]
        ax.plot(sub["N"], sub["P50"], "o-", color=CORES_CEN[cod],
                linewidth=2.0, label="P50")
        ax.fill_between(sub["N"], sub["P10"], sub["P90"],
                         color=CORES_CEN[cod], alpha=0.15, label="P10-P90")
        ax.plot(sub["N"], sub["IC95_low"], ":", color="gray",
                linewidth=1.0)
        ax.plot(sub["N"], sub["IC95_high"], ":", color="gray",
                linewidth=1.0, label="IC95%")
        ax.set_title(f"Cenario {cod}")
        ax.set_xlabel("N (amostras)")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[0].set_ylabel(r"$c_{ex}$ (R\$/kWh)")
    fig.suptitle("Convergencia do estimador MC (P50, P10-P90, IC95%)")
    fig.tight_layout()
    caminho = out / "fig_convergencia.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


def plotar_tornado(corr: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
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
    axes[0].set_ylabel("Parametro")
    fig.suptitle("Tornado - correlacao de Spearman parametro x c_ex")
    fig.tight_layout()
    caminho = out / "fig_tornado.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# Relatorio markdown
# ---------------------------------------------------------------------------
def gerar_relatorio(df: pd.DataFrame, stats: pd.DataFrame,
                     corr: pd.DataFrame, risco: pd.DataFrame,
                     conv: pd.DataFrame, out: Path, n: int) -> None:
    linhas = [
        "# Analise de Monte Carlo - bandas de incerteza do c_ex",
        "",
        f"N iteracoes por cenario: **{n}**    |    Total de avaliacoes: {3*n}",
        "",
        "## Variaveis amostradas",
        "",
        "| Parametro | Distribuicao | Faixa | Unidade | Fonte |",
        "|---|---|---|---|---|",
    ]
    for nome, spec in DISTRIBUICOES.items():
        tipo = spec["tipo"]
        args = spec["args"]
        if tipo == "triangular":
            faixa = f"Triangular({args[0]}, {args[1]}, {args[2]})"
        else:
            faixa = f"Uniforme({args[0]}, {args[1]})"
        linhas.append(
            f"| {nome} | {tipo} | {faixa} | {spec['unidade']} | {spec['fonte']} |"
        )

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

    linhas += [
        "",
        "## Sensibilidade (Spearman rho parametro x c_ex)",
        "",
        "Sinal de rho: positivo = aumenta c_ex ao crescer; negativo = reduz c_ex.",
        "Magnitude: |rho| proximo de 1 indica alta influencia.",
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

    # Risco - P(c_ex > threshold)
    linhas += [
        "## Analise de risco - P(c_ex > threshold)",
        "",
        "Probabilidade do custo exergoeconomico exceder valores de referencia:",
        "",
        "| Cenario | Threshold | Valor (R$/kWh) | P(c_ex > X) |",
        "|---|---|---:|---:|",
    ]
    for _, r in risco.iterrows():
        linhas.append(
            f"| {r['cenario']} | {r['threshold']} | "
            f"{r['valor_R_kWh']:.3f} | {r['P_excedencia_%']:.2f}% |"
        )

    # Convergencia
    linhas += [
        "",
        "## Convergencia do estimador (P50 vs N)",
        "",
        "| Cenario | N | P50 | P10-P90 | IC95% |",
        "|---|---:|---:|---|---|",
    ]
    for _, r in conv.iterrows():
        linhas.append(
            f"| {r['cenario']} | {int(r['N'])} | {r['P50']:.3f} | "
            f"[{r['P10']:.3f}, {r['P90']:.3f}] | "
            f"[{r['IC95_low']:.3f}, {r['IC95_high']:.3f}] |"
        )

    # Interpretacao
    linhas += [
        "",
        "## Interpretacao",
        "",
    ]
    for _, r in stats.iterrows():
        cen = r["cenario"]
        cv = r["coef_var_%"]
        banda = r["IC95_high"] - r["IC95_low"]
        linhas.append(
            f"- **Cenario {cen}**: c_ex = {r['P50']:.3f} R$/kWh (P50), "
            f"IC95% = [{r['IC95_low']:.3f}, {r['IC95_high']:.3f}] "
            f"(amplitude {banda:.3f}, CV = {cv:.1f}%). "
        )

    caminho = out / "relatorio_mc.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatorio salvo: {caminho}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(n: int = 1000, seed: int = 42) -> None:
    aplicar_estilo()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== MONTE CARLO ===  N = {n}   seed = {seed}")

    df = executar_mc(n, seed=seed)
    path_csv = OUT_DIR / "monte_carlo_resultados.csv"
    df.to_csv(path_csv, index=False)
    print(f"CSV salvo: {path_csv}  ({len(df)} linhas)")

    stats = estatisticas_por_cenario(df)
    corr = correlacoes_spearman(df)
    risco = analise_risco(df)
    conv = analise_convergencia(df)

    print("\n--- Estatisticas ---")
    print(stats.round(3).to_string(index=False))
    print("\n--- Correlacao Spearman ---")
    for cod in ["A", "B", "C"]:
        sub = corr[corr["cenario"] == cod].copy()
        sub = sub.reindex(sub["rho"].abs().sort_values(ascending=False).index)
        print(f"Cenario {cod}:")
        print(sub[["parametro", "rho"]].to_string(index=False))
        print()

    print("--- Analise de risco P(c_ex > threshold) ---")
    print(risco.round(3).to_string(index=False))
    print("\n--- Convergencia (ultimos N) ---")
    ult = conv.groupby("cenario").tail(1)
    print(ult.round(3).to_string(index=False))

    plotar_histogramas(df, OUT_DIR)
    plotar_cdf(df, OUT_DIR)
    plotar_tornado(corr, OUT_DIR)
    plotar_convergencia(conv, OUT_DIR)
    gerar_relatorio(df, stats, corr, risco, conv, OUT_DIR, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000,
                    help="Numero de iteracoes por cenario (default 1000).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(n=args.n, seed=args.seed)
