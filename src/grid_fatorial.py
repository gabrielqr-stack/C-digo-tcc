"""
grid_fatorial.py - Analise exploratoria do espaco de solucoes.

Modulo PARALELO ao pipeline das 15 configs nominais (C1-C15). Nao modifica
nenhum arquivo do fluxo principal; serve como capitulo autonomo de analise
robusta.

Dimensoes do grid:
  kWp_FV       in {0, 2, 4, 6, 8, 10, 12}
  kWh_BAT      in {0, 5, 10, 15, 20, 25}
  kW_EOL       in {0, 1, 3, 5}
  permite_DSL  in {False, True}

Total bruto:    7 x 6 x 4 x 2 = 336 combinacoes
Total filtrado: ~150-200 configs validas (regras de exclusao aplicadas)

Regras de exclusao (configs inviaveis):
  R1  FV=0 e EOL=0 e !DSL   -> nenhuma fonte primaria.
  R2  BAT>0 e FV=0 e EOL=0  -> bateria sem renovavel para carregar (inutil).
  R3  FV>=10 e BAT=0 e !DSL -> oversize FV sem armazenamento (curtail >80%).
  R4  EOL>=3 e BAT=0 e !DSL -> eolica sem armazenamento (curtail grande).

Saidas em outputs/grid/:
  grid_fatorial_completo.csv      tabela principal (1 linha / config x cenario)
  fig_pareto_{A,B,C}.png          fronteira custo x confiabilidade
  fig_heatmap_cex_{A,B,C}.png     superficie de resposta kWp_FV x kWh_BAT
  fig_sensibilidade_eolica.png    comparativo configs com/sem eolica

Mix energetico reporta apenas fontes PRIMARIAS (FV, EOL, Diesel). Bateria
aparece como armazenamento (capacidade, throughput, ciclos equivalentes).
Consistente com a metodologia adotada em relatorios.py (Fase 1).

CLI:
  python src/grid_fatorial.py [--horizonte 15]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Torna imports locais robustos quando executado de qualquer diretorio
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_BASE_DIR = str(_SCRIPT_DIR.parent)  # raiz do projeto (pasta PROJETO TCC)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cenarios import Cenario, construir_cenarios
from configuracoes import POR_CODIGO, POR_NOME, ConfiguracaoSistema
from despacho import ResultadoDespacho, simular_despacho
from exergoeconomia import (AnaliseExergoEconomicaHibrido,
                             ParametrosExergoEconomicos, analisar_sistema)
from fontes_renovaveis import (ModeloBateria, ModeloEolico, ModeloFotovoltaico,
                                ModeloGeradorDiesel)
from meteorologia import gerar_tmy_manaus
from plot_style import aplicar_estilo


# ---------------------------------------------------------------------------
# Niveis do grid
# ---------------------------------------------------------------------------
KWP_FV_LEVELS = [0, 2, 4, 6, 8, 10, 12]
KWH_BAT_LEVELS = [0, 5, 10, 15, 20, 25]
KW_EOL_LEVELS = [0, 1, 3, 5]
PERMITE_DSL_LEVELS = [False, True]

ETA_RT = 0.95  # mesmo valor usado em fontes_renovaveis.ModeloBateria


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConfiguracaoGrid:
    """Configuracao do grid fatorial (substitui o catalogo C1..C15)."""
    id: str                 # "G001", "G002", ...
    kWp_FV: float
    kWh_BAT: float
    kW_EOL: float
    permite_DSL: bool
    topologia: str          # "FV+BAT+DSL" ...
    grupo: str              # "baseline_diesel" / "hibrido_diesel" /
                            # "renovavel_puro" / "renovavel_armazenado"

    def to_configuracao_sistema(self) -> ConfiguracaoSistema:
        """Cria ConfiguracaoSistema compativel com despacho.simular_despacho."""
        return ConfiguracaoSistema(
            codigo=self.id,
            nome=self.topologia,
            familia=0,  # grid nao usa familias 1-4
            cor_familia="#888888",
            fontes={
                "diesel": bool(self.permite_DSL),
                "fv": self.kWp_FV > 0,
                "bateria": self.kWh_BAT > 0,
                "eolica": self.kW_EOL > 0,
                "hidro": False,  # grid fatorial atual nao varia hidrocinetica
            },
            descricao=f"grid fatorial: FV={self.kWp_FV}, BAT={self.kWh_BAT}, "
                      f"EOL={self.kW_EOL}, DSL={self.permite_DSL}",
        )


# ---------------------------------------------------------------------------
# Classificacao e filtros
# ---------------------------------------------------------------------------
def _topologia(fv: float, bat: float, eol: float, dsl: bool) -> str:
    partes: List[str] = []
    if fv > 0:
        partes.append("FV")
    if eol > 0:
        partes.append("EOL")
    if bat > 0:
        partes.append("BAT")
    if dsl:
        partes.append("DSL")
    return "+".join(partes) if partes else "nada"


def _grupo(fv: float, bat: float, eol: float, dsl: bool) -> str:
    if dsl and fv == 0 and eol == 0 and bat == 0:
        return "baseline_diesel"
    if dsl:
        return "hibrido_diesel"
    if bat > 0:
        return "renovavel_armazenado"
    return "renovavel_puro"


def _e_configuracao_valida(fv: float, bat: float, eol: float, dsl: bool) -> bool:
    """Filtra configs inviaveis. Ver docstring do modulo para regras."""
    # R1: nenhuma fonte primaria
    if fv == 0 and eol == 0 and not dsl:
        return False
    # R2: bateria sem renovavel para carregar (DSL+BAT inutil)
    if bat > 0 and fv == 0 and eol == 0:
        return False
    # R3: oversize FV sem armazenamento/backup
    if fv >= 10 and bat == 0 and not dsl:
        return False
    # R4: eolica grande sem armazenamento/backup
    if eol >= 3 and bat == 0 and not dsl:
        return False
    return True


# ---------------------------------------------------------------------------
# Geracao do grid
# ---------------------------------------------------------------------------
def gerar_grid_fatorial(registrar_no_catalogo: bool = True) -> List[ConfiguracaoGrid]:
    """Gera lista de configs validas do grid fatorial.

    Se `registrar_no_catalogo=True` (default), cada config eh tambem
    inserida em `configuracoes.POR_CODIGO` para que analisar_sistema()
    consiga fazer lookup via get_config(codigo). Sem isso o fallback de
    string matching falha porque "DSL" nao eh reconhecido como "DIESEL".
    """
    configs: List[ConfiguracaoGrid] = []
    i = 1
    for fv, bat, eol, dsl in itertools.product(
        KWP_FV_LEVELS, KWH_BAT_LEVELS, KW_EOL_LEVELS, PERMITE_DSL_LEVELS
    ):
        if not _e_configuracao_valida(fv, bat, eol, dsl):
            continue
        cfg = ConfiguracaoGrid(
            id=f"G{i:03d}",
            kWp_FV=float(fv),
            kWh_BAT=float(bat),
            kW_EOL=float(eol),
            permite_DSL=bool(dsl),
            topologia=_topologia(fv, bat, eol, dsl),
            grupo=_grupo(fv, bat, eol, dsl),
        )
        configs.append(cfg)
        if registrar_no_catalogo:
            cfg_sys = cfg.to_configuracao_sistema()
            POR_CODIGO[cfg_sys.codigo] = cfg_sys
            POR_NOME.setdefault(cfg_sys.nome, cfg_sys)
        i += 1
    return configs


# ---------------------------------------------------------------------------
# Simulacao de uma (config x cenario)
# ---------------------------------------------------------------------------
def _montar_sistema(config: ConfiguracaoGrid,
                    cenario: Cenario,
                    bsfc_g_kWh: float = 218.4) -> Dict[str, object]:
    """Instancia modelos das fontes com o sizing da config."""
    pot_diesel = max(cenario.pico_kW * 1.5, 3.0)
    return {
        "fv": ModeloFotovoltaico(pot_instalada_kWp=max(config.kWp_FV, 0.0)),
        "eolica": ModeloEolico(pot_nominal_kW=max(config.kW_EOL, 0.001),
                                altura_hub_m=cenario.altura_hub_eolico_m),
        "bateria": ModeloBateria(capacidade_kWh=max(config.kWh_BAT, 0.001)),
        "diesel": ModeloGeradorDiesel(pot_nominal_kW=pot_diesel,
                                       BSFC_g_kWh=bsfc_g_kWh),
    }


def simular_config_grid(
    config: ConfiguracaoGrid,
    cenario: Cenario,
    meteo: pd.DataFrame,
    params: ParametrosExergoEconomicos,
) -> Tuple[ResultadoDespacho, AnaliseExergoEconomicaHibrido]:
    """Simula despacho 8760h e analise exergoeconomica de uma config x cenario."""
    sistema = _montar_sistema(config, cenario)
    cfg_sys = config.to_configuracao_sistema()

    r = simular_despacho(
        configuracao=cfg_sys,
        cenario=cenario,
        meteo=meteo,
        fv=sistema["fv"],
        eolica=sistema["eolica"],
        bateria=sistema["bateria"],
        diesel=sistema["diesel"],
    )
    a = analisar_sistema(
        r=r,
        cenario=cenario,
        fv=sistema["fv"],
        eolica=sistema["eolica"],
        bateria=sistema["bateria"],
        diesel=sistema["diesel"],
        p=params,
    )
    return r, a


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------
def executar_grid_fatorial(
    cenarios: Dict[str, Cenario],
    meteo: pd.DataFrame,
    params: ParametrosExergoEconomicos,
    output_dir: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Roda (config x cenario) para todo o grid. Retorna DataFrame consolidado."""
    configs = gerar_grid_fatorial()
    n_total = len(configs) * len(cenarios)
    if verbose:
        print(f"\n=== GRID FATORIAL ===")
        print(f"Configs validas: {len(configs)}")
        print(f"Cenarios:        {len(cenarios)}")
        print(f"Simulacoes:      {n_total}")
        print()

    linhas: List[Dict] = []
    t0 = time.time()
    cont = 0
    for cfg in configs:
        for cod_cen, cen in cenarios.items():
            cont += 1
            r, a = simular_config_grid(cfg, cen, meteo, params)

            E_carga = a.energia_carga_kWh_ano or cen.consumo_anual_kWh or 1.0

            def e_util(nome: str) -> float:
                f = a.fontes.get(nome)
                return f.energia_util_kWh_ano if f else 0.0

            e_fv = e_util("FV")
            e_eol = e_util("Eolica")
            e_dsl = e_util("Diesel")

            bat_throughput = getattr(r, "energia_bat_desc_kWh", 0.0) or 0.0
            bat_ciclos = (bat_throughput / cfg.kWh_BAT) if cfg.kWh_BAT > 0 else 0.0
            perdas_bat = (1.0 - ETA_RT) * bat_throughput / ETA_RT
            curtail_fv = getattr(r, "energia_fv_curtail_kWh", 0.0) or 0.0
            curtail_eol = getattr(r, "energia_eol_curtail_kWh", 0.0) or 0.0

            linhas.append({
                "config_id": cfg.id,
                "cenario": cod_cen,
                "topologia": cfg.topologia,
                "grupo": cfg.grupo,
                "kWp_FV": cfg.kWp_FV,
                "kWh_BAT": cfg.kWh_BAT,
                "kW_EOL": cfg.kW_EOL,
                "permite_DSL": cfg.permite_DSL,
                # fontes primarias
                "share_FV_%": e_fv / E_carga * 100.0,
                "share_EOL_%": e_eol / E_carga * 100.0,
                "share_Diesel_%": e_dsl / E_carga * 100.0,
                "confiabilidade_%": a.indice_confiabilidade_pct,
                "deficit_kWh_ano": a.deficit_anual_kWh,
                # auxiliares bateria
                "bat_throughput_kWh_ano": bat_throughput,
                "bat_ciclos_equiv_ano": bat_ciclos,
                "perdas_bat_kWh_ano": perdas_bat,
                "curtailment_FV_kWh_ano": curtail_fv,
                "curtailment_EOL_kWh_ano": curtail_eol,
                # metricas exergoeconomicas
                "CAPEX_R": a.capex_total_R,
                "custo_anual_R": a.custo_anual_total_R,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "c_ex_R_kWh": a.custo_exergia_global_R_por_kWh,
                "eta_ex_%": a.eficiencia_exergetica_global * 100.0,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                # identificador de pontos elegiveis (confiab alta)
                "elegivel_confiab95": a.indice_confiabilidade_pct >= 95.0,
            })

            if verbose and cont % 50 == 0:
                elapsed = time.time() - t0
                eta = elapsed / cont * (n_total - cont)
                print(f"  [{cont:4d}/{n_total}] {elapsed:5.1f}s  ETA {eta:5.1f}s")

    df = pd.DataFrame(linhas)
    os.makedirs(output_dir, exist_ok=True)
    caminho_csv = os.path.join(output_dir, "grid_fatorial_completo.csv")
    df.to_csv(caminho_csv, index=False)
    if verbose:
        print(f"\nCSV salvo: {caminho_csv}")
        print(f"Tempo total: {time.time() - t0:.1f}s")
    return df


# ---------------------------------------------------------------------------
# Sumario estatistico
# ---------------------------------------------------------------------------
def gerar_sumario_grid(df: pd.DataFrame) -> None:
    """Imprime sumario descritivo do grid."""
    print("\n=== SUMARIO DO GRID FATORIAL ===")
    n_configs = df["config_id"].nunique()
    print(f"Total de configuracoes: {n_configs}")
    print(f"Total de simulacoes:    {len(df)}")

    print("\nDistribuicao por grupo:")
    print(df.groupby("grupo")["config_id"].nunique().sort_values(ascending=False))

    print("\nDistribuicao por topologia (top 10):")
    print(df.groupby("topologia")["config_id"].nunique().sort_values(ascending=False).head(10))

    print("\nConfiabilidade media por grupo:")
    print(df.groupby("grupo")["confiabilidade_%"].mean().round(1))

    print("\nc_ex medio por grupo [R$/kWh]:")
    print(df.groupby("grupo")["c_ex_R_kWh"].mean().round(3))

    print("\nMelhores configs por cenario (c_ex minimo, confiab >= 95%):")
    for cod in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod) & (df["confiabilidade_%"] >= 95.0)]
        if sub.empty:
            print(f"  {cod}: nenhuma config com confiab >= 95%")
            continue
        best = sub.sort_values("c_ex_R_kWh").head(3)
        print(f"  {cod}:")
        for _, row in best.iterrows():
            print(f"    {row['config_id']} {row['topologia']:15s}  "
                  f"FV={row['kWp_FV']:4.0f} BAT={row['kWh_BAT']:4.0f} "
                  f"EOL={row['kW_EOL']:3.0f}  c_ex={row['c_ex_R_kWh']:.3f} "
                  f"confiab={row['confiabilidade_%']:5.1f}%")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
CORES_GRUPO = {
    "baseline_diesel": "#7f7f7f",
    "hibrido_diesel": "#2171b5",
    "renovavel_puro": "#74c476",
    "renovavel_armazenado": "#005a32",
}


def plotar_pareto(df: pd.DataFrame, output_dir: str) -> None:
    """Plota fronteira de Pareto c_ex x confiabilidade por cenario."""
    for cod in sorted(df["cenario"].unique()):
        sub = df[df["cenario"] == cod]
        fig, ax = plt.subplots(figsize=(8, 6))
        for grp, cor in CORES_GRUPO.items():
            seg = sub[sub["grupo"] == grp]
            if seg.empty:
                continue
            ax.scatter(seg["confiabilidade_%"], seg["c_ex_R_kWh"],
                       c=cor, s=30, alpha=0.55, edgecolors="none", label=grp)
        # Pareto: lado inferior-direito (alta confiab, baixo c_ex)
        ok = sub[sub["confiabilidade_%"] >= 50.0].copy()
        ok = ok.sort_values("confiabilidade_%", ascending=False)
        pareto: List = []
        best_cex = np.inf
        for _, row in ok.iterrows():
            if row["c_ex_R_kWh"] < best_cex:
                pareto.append(row)
                best_cex = row["c_ex_R_kWh"]
        if pareto:
            pdf = pd.DataFrame(pareto).sort_values("confiabilidade_%")
            ax.plot(pdf["confiabilidade_%"], pdf["c_ex_R_kWh"],
                    "-", color="crimson", linewidth=1.8,
                    label="Fronteira Pareto", zorder=5)
            ax.scatter(pdf["confiabilidade_%"], pdf["c_ex_R_kWh"],
                       color="crimson", s=55, edgecolors="black",
                       linewidth=0.8, zorder=6)
        ax.axvline(95.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.text(95.2, ax.get_ylim()[1] * 0.95, "confiab 95%",
                fontsize=9, color="black", alpha=0.7)
        ax.set_xlabel("Confiabilidade (%)")
        ax.set_ylabel(r"$c_{ex}$ global (R\$/kWh$_{ex}$)")
        ax.set_title(f"Pareto custo-exergetico x confiabilidade - Cenario {cod}")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        caminho = os.path.join(output_dir, f"fig_pareto_{cod}.png")
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        print(f"Figura salva: {caminho}")


def plotar_heatmap_cex(df: pd.DataFrame, output_dir: str,
                       confiab_min: float = 95.0) -> None:
    """Heatmap kWp_FV x kWh_BAT (cor = min c_ex) para configs FV+BAT puro.

    Celulas com confiabilidade < confiab_min ficam cinza (nao-viaveis) e
    exibem apenas a confiab. Celulas viaveis exibem c_ex + confiab.
    Evita a leitura enganosa de "BAT=0 e c_ex baixo" que aparecia antes.
    """
    for cod in sorted(df["cenario"].unique()):
        sub = df[(df["cenario"] == cod)
                 & (~df["permite_DSL"])
                 & (df["kW_EOL"] == 0)]
        if sub.empty:
            continue
        piv_cex = sub.pivot_table(index="kWh_BAT", columns="kWp_FV",
                                   values="c_ex_R_kWh", aggfunc="min")
        piv_conf = sub.pivot_table(index="kWh_BAT", columns="kWp_FV",
                                    values="confiabilidade_%", aggfunc="max")
        piv_cex = piv_cex.sort_index(ascending=False)
        piv_conf = piv_conf.reindex(piv_cex.index)[piv_cex.columns]

        # Mascara: celulas com confiab < confiab_min ou sem dados
        viavel = (piv_conf >= confiab_min).values
        cex_viavel = np.where(viavel, piv_cex.values, np.nan)

        fig, ax = plt.subplots(figsize=(8.5, 6))
        cmap = plt.get_cmap("viridis_r").copy()
        cmap.set_bad(color="#dddddd")  # NaN -> cinza claro
        im = ax.imshow(cex_viavel, aspect="auto", cmap=cmap, origin="upper")

        ax.set_xticks(range(len(piv_cex.columns)))
        ax.set_xticklabels([f"{v:.0f}" for v in piv_cex.columns])
        ax.set_yticks(range(len(piv_cex.index)))
        ax.set_yticklabels([f"{v:.0f}" for v in piv_cex.index])
        ax.set_xlabel("kWp_FV")
        ax.set_ylabel("kWh_BAT")
        ax.set_title(
            f"$c_{{ex}}$ [R\\$/kWh] - FV+BAT sem diesel - Cenario {cod}\n"
            f"(celulas cinza: confiab < {confiab_min:.0f}%)"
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
        fig.tight_layout()
        caminho = os.path.join(output_dir, f"fig_heatmap_cex_{cod}.png")
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        print(f"Figura salva: {caminho}")


def plotar_sensibilidade_eolica(df: pd.DataFrame, output_dir: str) -> None:
    """Compara c_ex medio de configs com vs sem eolica, por grupo."""
    df2 = df.copy()
    df2["com_EOL"] = df2["kW_EOL"] > 0
    res = (df2.groupby(["cenario", "grupo", "com_EOL"])["c_ex_R_kWh"]
             .mean().reset_index())

    grupos = ["hibrido_diesel", "renovavel_puro", "renovavel_armazenado"]
    cenarios_cod = sorted(df["cenario"].unique())

    fig, axes = plt.subplots(1, len(cenarios_cod),
                              figsize=(4.5 * len(cenarios_cod), 5),
                              sharey=True)
    if len(cenarios_cod) == 1:
        axes = [axes]
    for ax, cod in zip(axes, cenarios_cod):
        sub = res[res["cenario"] == cod]
        x = np.arange(len(grupos))
        largura = 0.35
        y_sem = [sub[(sub["grupo"] == g) & (~sub["com_EOL"])]["c_ex_R_kWh"].mean()
                 for g in grupos]
        y_com = [sub[(sub["grupo"] == g) & (sub["com_EOL"])]["c_ex_R_kWh"].mean()
                 for g in grupos]
        ax.bar(x - largura / 2, y_sem, largura, label="sem EOL",
               color="#74c476", edgecolor="black", linewidth=0.5)
        ax.bar(x + largura / 2, y_com, largura, label="com EOL",
               color="#2171b5", edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("_", "\n") for g in grupos],
                            fontsize=9)
        ax.set_title(f"Cenario {cod}")
        ax.set_ylabel(r"$c_{ex}$ medio (R\$/kWh)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(fontsize=9)
    fig.suptitle("Sensibilidade a presenca de eolica (grid fatorial)",
                  fontsize=11)
    fig.tight_layout()
    caminho = os.path.join(output_dir, "fig_sensibilidade_eolica.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"Figura salva: {caminho}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(horizonte_anos: int = 15, output_dir: str = None) -> None:
    aplicar_estilo()
    t0 = time.time()

    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    params = ParametrosExergoEconomicos(vida_projeto_anos=horizonte_anos)

    # Default: outputs/grid na RAIZ do projeto (nao em src/outputs/grid)
    if output_dir is None:
        output_dir = os.path.join(_BASE_DIR, "outputs", "grid")
    os.makedirs(output_dir, exist_ok=True)

    df = executar_grid_fatorial(cenarios, meteo, params, output_dir)
    gerar_sumario_grid(df)

    print("\n--- Gerando figuras ---")
    plotar_pareto(df, output_dir)
    plotar_heatmap_cex(df, output_dir)
    plotar_sensibilidade_eolica(df, output_dir)

    print(f"\n[{time.time() - t0:.1f}s] grid fatorial completo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizonte", type=int, default=15,
                    help="Horizonte de projeto em anos (default 15).")
    ap.add_argument("--output", type=str, default=None,
                    help="Diretorio de saida (default: <raiz>/outputs/grid).")
    args = ap.parse_args()
    main(horizonte_anos=args.horizonte, output_dir=args.output)
