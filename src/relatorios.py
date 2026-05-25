"""
relatorios.py — Geracao de tabelas CSV, figuras comparativas e relatorio PDF
consolidado a partir dos resultados de despacho, exergoeconomia e projecao.

Saidas:
  outputs/tabelas/   CSVs: despacho_<cen>.csv, exergoeconomia_<cen>.csv,
                     projecao_<cen>_<cfg>.csv, resumo_global.csv
  outputs/figuras/   PNGs: despacho_<cen>_<cfg>.png, comparativo_LCOE.png,
                     comparativo_VPL.png, comparativo_renov.png,
                     projecao_VPL_<cen>.png, projecao_LCOE_<cen>.png
  outputs/relatorio.pdf  relatorio consolidado
"""
from __future__ import annotations

import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cenarios import Cenario
from configuracoes import (CODIGOS_COM_DIESEL, COR_FAMILIA_1, COR_FAMILIA_4,
                           POR_CODIGO,
                           cor as cor_config,
                           familia_de, get as get_config, rotulo as rotulo_config)
from despacho import ResultadoDespacho
from exergoeconomia import AnaliseExergoEconomicaHibrido


DIR_TABELAS = "outputs/tabelas"
DIR_FIGURAS = "outputs/figuras"

# Import tardio do modulo de otimizacao (pode nao estar sendo usado)
try:
    from otimizacao import (NOME_CONFIG_OTIMA, CODIGO_CONFIG_OTIMA,
                            ResultadoPipelineOtimizacao)
except ImportError:
    NOME_CONFIG_OTIMA = "CONFIG OTIMA"
    CODIGO_CONFIG_OTIMA = "OTIMO"
    ResultadoPipelineOtimizacao = None  # type: ignore


def _cfg_to_codigo(cfg_key: str) -> str:
    """Mapeia a chave de config (codigo ou nome) para codigo C1..C15.

    Tolerante a ruido: aceita 'C6', 'DIESEL+FV+BAT', 'CONFIG OTIMA (C6)'.
    """
    if cfg_key in POR_CODIGO:
        return cfg_key
    try:
        return get_config(cfg_key).codigo
    except KeyError:
        if "OTIMA" in cfg_key.upper():
            return CODIGO_CONFIG_OTIMA
        return cfg_key


def _cfg_cor(cfg_key: str) -> str:
    try:
        return cor_config(_cfg_to_codigo(cfg_key))
    except KeyError:
        return "#888888"


def _cfg_label(cfg_key: str) -> str:
    cod = _cfg_to_codigo(cfg_key)
    try:
        return rotulo_config(cod)
    except KeyError:
        return cfg_key


def _ensure_dirs(base_dir: str) -> None:
    for sub in (DIR_TABELAS, DIR_FIGURAS):
        os.makedirs(os.path.join(base_dir, sub), exist_ok=True)


# ---------------------------------------------------------------------------
# Tabelas CSV
# ---------------------------------------------------------------------------
def salvar_tabelas_despacho(
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
) -> None:
    """resultados[codigo_cen][cfg] -> ResultadoDespacho."""
    for cod, por_cfg in resultados.items():
        linhas = []
        for cfg, r in por_cfg.items():
            cod_cfg = _cfg_to_codigo(cfg)
            linhas.append({
                "codigo_config": cod_cfg,
                "familia": getattr(r, "familia", 0) or familia_de(cod_cfg) if cod_cfg in POR_CODIGO else 0,
                "configuracao": cfg,
                "diesel_L_ano": r.consumo_diesel_L_ano,
                "E_diesel_kWh": r.energia_diesel_kWh,
                "E_fv_util_kWh": r.energia_fv_util_kWh,
                "E_fv_curtail_kWh": r.energia_fv_curtail_kWh,
                "E_eol_util_kWh": r.energia_eol_util_kWh,
                "E_eol_curtail_kWh": r.energia_eol_curtail_kWh,
                "E_bat_desc_kWh": r.energia_bat_desc_kWh,
                "E_bat_carga_kWh": r.energia_bat_carga_kWh,
                "horas_motor": r.horas_motor_ligado,
                "deficit_kWh": r.deficit_total_kWh,
                "deficit_percentual": getattr(r, "deficit_percentual", 0.0),
                "confiabilidade_pct": getattr(r, "indice_confiabilidade", 100.0),
                "fracao_renovavel": r.fracao_renovavel,
            })
        df = pd.DataFrame(linhas)
        df.to_csv(os.path.join(base_dir, DIR_TABELAS, f"despacho_{cod}.csv"),
                  index=False)


def salvar_tabelas_exergoeconomia(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    base_dir: str,
) -> None:
    for cod, por_cfg in analises.items():
        linhas = []
        for cfg, a in por_cfg.items():
            cod_cfg = _cfg_to_codigo(cfg)
            linhas.append({
                "codigo_config": cod_cfg,
                "familia": getattr(a, "familia", 0) or (familia_de(cod_cfg) if cod_cfg in POR_CODIGO else 0),
                "configuracao": cfg,
                "CAPEX_R": a.capex_total_R,
                "anuidade_R": a.anuidade_total_R,
                "om_R_ano": a.om_total_R,
                "combustivel_R_ano": a.combustivel_total_R,
                "ambiental_R_ano": a.ambiental_total_R,
                "custo_anual_R": a.custo_anual_total_R,
                "LCOE_R_kWh": a.LCOE_R_por_kWh,
                "c_ex_global_R_kWh": a.custo_exergia_global_R_por_kWh,
                "eta_ex_global": a.eficiencia_exergetica_global,
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                "deficit_anual_kWh": getattr(a, "deficit_anual_kWh", 0.0),
                "confiabilidade_pct": getattr(a, "indice_confiabilidade_pct", 100.0),
            })
        df = pd.DataFrame(linhas)
        df.to_csv(os.path.join(base_dir, DIR_TABELAS, f"exergoeconomia_{cod}.csv"),
                  index=False)


def salvar_tabelas_projecao(
    projecoes: Dict[str, Dict[str, pd.DataFrame]],
    base_dir: str,
) -> None:
    for cod, por_cfg in projecoes.items():
        for cfg, df in por_cfg.items():
            safe_cfg = cfg.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
            df.to_csv(os.path.join(base_dir, DIR_TABELAS,
                                   f"projecao_{cod}_{safe_cfg}.csv"), index=False)


def salvar_resumo_global(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    projecoes: Dict[str, Dict[str, pd.DataFrame]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
) -> pd.DataFrame:
    linhas = []
    for cod, por_cfg in analises.items():
        for cfg, a in por_cfg.items():
            df_proj = projecoes[cod][cfg]
            r = resultados[cod][cfg]
            h = df_proj.attrs.get("horizonte_anos", 15)
            cod_cfg = _cfg_to_codigo(cfg)
            # Filosofia v5 (motor obrigatorio + R8b): so configs com diesel
            # sao compativeis. Configs sem diesel (C17-C30) ficam como
            # controle teorico (fronteira sem R8b), nao recomendacao.
            # A sentinela "OTIMO" da solucao LP e sempre compativel v5
            # porque o LP/MILP impoe motor obrigatorio.
            compativel_v5 = (cod_cfg in CODIGOS_COM_DIESEL
                             or cod_cfg == CODIGO_CONFIG_OTIMA)
            linhas.append({
                "cenario": cod,
                "codigo_config": cod_cfg,
                "familia": (familia_de(cod_cfg) if cod_cfg in POR_CODIGO else 0),
                "configuracao": cfg,
                "horizonte_anos": h,
                "compativel_v5": compativel_v5,
                "CAPEX_R": a.capex_total_R,
                "CAPEX_extra_vs_diesel_R": df_proj.attrs.get("capex_extra_vs_diesel"),
                "LCOE_ano1_R_kWh": a.LCOE_R_por_kWh,
                f"LCOE_medio{h}a_R_kWh": df_proj["LCOE_R_por_kWh"].mean(),
                "c_ex_global_R_kWh": a.custo_exergia_global_R_por_kWh,
                "eta_ex_global": a.eficiencia_exergetica_global,
                f"VPL_{h}a_R": df_proj.attrs.get("VPL_final"),
                # ── Indicadores financeiros (Eng. Economica) ──────────
                "TIR_aa": df_proj.attrs.get("TIR_aa"),
                "IBC": df_proj.attrs.get("IBC"),
                "status_financeiro": df_proj.attrs.get("status_financeiro"),
                "payback_simples_anos": df_proj.attrs.get("payback_simples"),
                "payback_descontado_anos": df_proj.attrs.get("payback_descontado"),
                "receita_carbono_total_R": df_proj.attrs.get(
                    "receita_carbono_total_R", 0.0),
                # ── Confiabilidade e fracoes ──────────────────────────
                "fracao_renovavel": r.fracao_renovavel,
                "confiabilidade_pct": getattr(r, "indice_confiabilidade", 100.0),
                "deficit_anual_kWh": getattr(a, "deficit_anual_kWh", 0.0),
                "CO2_ton_ano": a.co2_emitido_ton_ano,
                f"CO2_{h}a_ton": df_proj["co2_acumulado_ton"].iloc[-1],
                f"CO2_evitado_{h}a_ton": df_proj["co2_evitado_ton"].iloc[-1],
                "eolica_viavel": a.eolica_viavel,
                "custo_marginal_eolico_R_kWh": a.custo_marginal_eolico_R_kWh,
                "eolica_vantagem_R_kWh": a.eolica_vantagem_R_kWh,
            })
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(base_dir, DIR_TABELAS, "resumo_global.csv"), index=False)
    return df


def salvar_tabela_exergoeconomica_comparativa(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    projecoes: Dict[str, Dict[str, pd.DataFrame]],
    base_dir: str,
) -> pd.DataFrame:
    """Tabela dedicada com os indicadores exergoeconomicos primarios (SPECO).

    Colunas:
      cenario, configuracao, c_ex_global (R$/kWh_ex), eta_ex_global (%),
      c_ex_FV, c_ex_Eol, c_ex_Bat, c_ex_Diesel,
      f_k_FV, f_k_Eol, f_k_Bat, f_k_Diesel,
      y_d_FV, y_d_Eol, y_d_Bat, y_d_Diesel (% exergia destruida por fonte),
      VPL_R, ranking
    """
    linhas = []
    for cod, por_cfg in analises.items():
        for cfg, a in por_cfg.items():
            df_proj = projecoes[cod][cfg]

            def cx(nome):
                f = a.fontes.get(nome)
                return f.custo_exergia_R_por_kWh if f else 0.0

            def fk(nome):
                return a.fator_custo_por_componente.get(nome, 0.0)

            def yd(nome):
                return a.taxa_destruicao_exergia_frac.get(nome, 0.0)

            def e_util(nome):
                f = a.fontes.get(nome)
                return f.energia_util_kWh_ano if f else 0.0

            # Mix energetico: % da demanda anual atendido por cada FONTE PRIMARIA
            # (FV, Eolica, Diesel). Bateria nao eh fonte (armazenamento) e por
            # isso nao entra no mix. Regra: sum(shares) = confiabilidade_%.
            E_carga = getattr(a, "energia_carga_kWh_ano", 0.0) or 1.0
            share_fv = e_util("FV") / E_carga * 100.0
            share_eol = e_util("Eolica") / E_carga * 100.0
            share_hid = e_util("Hidrocinetica") / E_carga * 100.0
            share_dsl = e_util("Diesel") / E_carga * 100.0

            cod_cfg = _cfg_to_codigo(cfg)
            linhas.append({
                "cenario": cod,
                "codigo_config": cod_cfg,
                "familia": getattr(a, "familia", 0) or (familia_de(cod_cfg) if cod_cfg in POR_CODIGO else 0),
                "configuracao": cfg,
                "c_ex_global_R_kWh": a.custo_exergia_global_R_por_kWh,
                "eta_ex_global_pct": a.eficiencia_exergetica_global * 100.0,
                "confiabilidade_pct": getattr(a, "indice_confiabilidade_pct", 100.0),
                "deficit_anual_kWh": getattr(a, "deficit_anual_kWh", 0.0),
                "c_ex_FV_R_kWh": cx("FV"),
                "c_ex_Eolica_R_kWh": cx("Eolica"),
                "c_ex_Hidro_R_kWh": cx("Hidrocinetica"),
                "c_ex_Bateria_R_kWh": cx("Bateria"),
                "c_ex_Diesel_R_kWh": cx("Diesel"),
                "fk_FV": fk("FV"),
                "fk_Eolica": fk("Eolica"),
                "fk_Hidro": fk("Hidrocinetica"),
                "fk_Bateria": fk("Bateria"),
                "fk_Diesel": fk("Diesel"),
                "yD_FV_pct": yd("FV") * 100,
                "yD_Eolica_pct": yd("Eolica") * 100,
                "yD_Hidro_pct": yd("Hidrocinetica") * 100,
                "yD_Bateria_pct": yd("Bateria") * 100,
                "yD_Diesel_pct": yd("Diesel") * 100,
                "share_FV_%": share_fv,
                "share_EOL_%": share_eol,
                "share_HID_%": share_hid,
                "share_Diesel_%": share_dsl,
                "VPL_R": df_proj.attrs.get("VPL_final"),
                "horizonte_anos": df_proj.attrs.get("horizonte_anos"),
            })
    df = pd.DataFrame(linhas)
    # Ranqueamento dentro de cada cenario pelo c_ex global (menor = melhor)
    df["rank_exergoeconomico"] = df.groupby("cenario")["c_ex_global_R_kWh"].rank(
        method="min").astype(int)
    df = df.sort_values(["cenario", "rank_exergoeconomico"]).reset_index(drop=True)
    df.to_csv(os.path.join(base_dir, DIR_TABELAS,
                           "tabela_exergoeconomica_comparativa.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _fechar(fig, caminho: str) -> None:
    fig.tight_layout()
    fig.savefig(caminho, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figura_despacho_dia(
    r: ResultadoDespacho, cen: Cenario, cfg: str,
    dia_inicio: int, base_dir: str,
) -> str:
    """Plota despacho horario de um intervalo de 7 dias a partir de dia_inicio (1-based)."""
    h0 = (dia_inicio - 1) * 24
    h1 = min(h0 + 7 * 24, len(r.df))
    sub = r.df.iloc[h0:h1].copy()
    t = np.arange(len(sub))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.fill_between(t, 0, sub["P_fv_kW"], label="FV", color="#f2b44f", alpha=0.85)
    base = sub["P_fv_kW"].values
    ax1.fill_between(t, base, base + sub["P_eol_kW"], label="Eolica",
                     color="#4fa3d8", alpha=0.85)
    base = base + sub["P_eol_kW"].values
    ax1.fill_between(t, base, base + sub["P_bat_desc_kW"], label="Bateria desc",
                     color="#6bbf59", alpha=0.85)
    base = base + sub["P_bat_desc_kW"].values
    ax1.fill_between(t, base, base + sub["P_diesel_kW"], label="Diesel",
                     color="#8a8a8a", alpha=0.85)
    ax1.plot(t, sub["carga_kW"], "k-", lw=1.8, label="Carga")
    ax1.set_ylabel("Potencia (kW)")
    ax1.set_title(f"Cenario {cen.codigo} — {cfg} (7 dias, inicio dia {dia_inicio})")
    ax1.legend(ncol=5, loc="upper center", fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(t, sub["SoC"] * 100, "-", color="#6bbf59", lw=1.5)
    ax2.set_ylabel("SoC bateria (%)")
    ax2.set_xlabel("Hora da semana")
    ax2.set_ylim(0, 100)
    ax2.grid(alpha=0.3)

    safe_cfg = cfg.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"despacho_{cen.codigo}_{safe_cfg}.png")
    _fechar(fig, caminho)
    return caminho


def figura_comparativa_barras(
    resumo: pd.DataFrame, campo: str, ylabel: str, titulo: str,
    base_dir: str, nome_arquivo: str, escala: float = 1.0,
    ordenar_por: str = "configuracao",
) -> str:
    fig, ax = plt.subplots(figsize=(13, 5.5))
    df = resumo.copy()
    # Coluna 'chave' para indexar: codigo se existir, senao configuracao
    if "codigo_config" in df.columns:
        df["__chave__"] = df["codigo_config"].fillna("").where(
            df["codigo_config"].astype(bool), df["configuracao"])
    else:
        df["__chave__"] = df["configuracao"]
    pivot = df.pivot(index="__chave__", columns="cenario", values=campo) * escala
    # Ordena pelo numero do codigo se possivel
    def _ord(key: str):
        if isinstance(key, str) and key.startswith("C"):
            try:
                return int(key[1:])
            except ValueError:
                return 999
        return 999
    pivot = pivot.reindex(sorted(pivot.index, key=_ord))
    pivot.plot(kind="bar", ax=ax, width=0.78, edgecolor="black", linewidth=0.4)
    # Pinta cada barra pelo codigo (cor da familia)
    n_cen = len(pivot.columns)
    n_cfg = len(pivot.index)
    for idx, cod_cfg in enumerate(pivot.index):
        cor = _cfg_cor(cod_cfg)
        for j in range(n_cen):
            bar_index = j * n_cfg + idx
            if bar_index < len(ax.patches):
                ax.patches[bar_index].set_facecolor(cor)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.set_xlabel("")
    ax.legend(title="Cenario")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0, ha="center")
    caminho = os.path.join(base_dir, DIR_FIGURAS, nome_arquivo)
    _fechar(fig, caminho)
    return caminho


def figura_projecao_VPL(
    projecoes_cen: Dict[str, pd.DataFrame], cod: str, base_dir: str,
) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    for cfg, df in projecoes_cen.items():
        ax.plot(df["ano"], df["vpl_acumulado_R"] / 1000.0, label=cfg, lw=1.7)
    ax.axhline(0, color="k", lw=0.8, linestyle="--")
    ax.set_xlabel("Ano")
    ax.set_ylabel("VPL acumulado (R$ mil)")
    ax.set_title(f"Projecao VPL 25 anos — Cenario {cod}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"projecao_VPL_{cod}.png")
    _fechar(fig, caminho)
    return caminho


def figura_projecao_LCOE(
    projecoes_cen: Dict[str, pd.DataFrame], cod: str, base_dir: str,
) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    for cfg, df in projecoes_cen.items():
        ax.plot(df["ano"], df["LCOE_R_por_kWh"], label=cfg, lw=1.7)
    ax.set_xlabel("Ano")
    ax.set_ylabel("LCOE (R$/kWh)")
    ax.set_title(f"LCOE anual projetado — Cenario {cod}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"projecao_LCOE_{cod}.png")
    _fechar(fig, caminho)
    return caminho


def figura_cex_por_fonte(
    analises_cen: Dict[str, AnaliseExergoEconomicaHibrido],
    cod: str, base_dir: str,
) -> str:
    """Custo exergetico por fonte em cada configuracao do cenario."""
    cfgs = list(analises_cen.keys())
    fontes_nomes = ["FV", "Eolica", "Bateria", "Diesel"]
    dados = {f: [] for f in fontes_nomes}
    for cfg, a in analises_cen.items():
        for nome in fontes_nomes:
            f = a.fontes.get(nome)
            dados[nome].append(f.custo_exergia_R_por_kWh if f else np.nan)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(cfgs))
    w = 0.2
    cores = ["#f2b44f", "#4fa3d8", "#6bbf59", "#8a8a8a"]
    for i, nome in enumerate(fontes_nomes):
        vals = np.array(dados[nome], dtype=float)
        mask = ~np.isnan(vals)
        ax.bar(x[mask] + (i - 1.5) * w, vals[mask], w, label=nome, color=cores[i],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("$c_{ex}$ (R$/kWh_{ex}$)")
    ax.set_title(f"Custo exergetico por fonte — Cenario {cod}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"cex_fontes_{cod}.png")
    _fechar(fig, caminho)
    return caminho


def figura_fator_custo_e_destruicao(
    analises_cen: Dict[str, AnaliseExergoEconomicaHibrido],
    cod: str, base_dir: str,
) -> str:
    """f_k e y_D (destruicao de exergia) por fonte, agregando sobre configuracoes."""
    fontes_nomes = ["FV", "Eolica", "Bateria", "Diesel"]
    fk_medio = {n: [] for n in fontes_nomes}
    yd_medio = {n: [] for n in fontes_nomes}
    for cfg, a in analises_cen.items():
        for n in fontes_nomes:
            if n in a.fontes:
                fk_medio[n].append(a.fator_custo_por_componente.get(n, np.nan))
                yd_medio[n].append(a.taxa_destruicao_exergia_frac.get(n, np.nan))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(fontes_nomes))
    fk_vals = [np.nanmean(fk_medio[n]) if fk_medio[n] else 0.0 for n in fontes_nomes]
    yd_vals = [np.nanmean(yd_medio[n]) * 100 if yd_medio[n] else 0.0 for n in fontes_nomes]
    cores = ["#f2b44f", "#4fa3d8", "#6bbf59", "#8a8a8a"]
    ax1.bar(x, fk_vals, color=cores, edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels(fontes_nomes)
    ax1.set_ylabel("$f_k$ (CAPEX/custo total)")
    ax1.set_title(f"Fator de custo por fonte — Cenario {cod}")
    ax1.set_ylim(0, 1); ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, yd_vals, color=cores, edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x); ax2.set_xticklabels(fontes_nomes)
    ax2.set_ylabel("$y_D$ (% de exergia destruida)")
    ax2.set_title(f"Taxa de destruicao por fonte — Cenario {cod}")
    ax2.grid(axis="y", alpha=0.3)
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"fk_yD_{cod}.png")
    _fechar(fig, caminho)
    return caminho


def salvar_tabela_percentuais_configs(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    despachos: Dict[str, Dict[str, ResultadoDespacho]],
    cenarios: Dict[str, Cenario],
    base_dir: str,
    resultado_otim=None,
) -> pd.DataFrame:
    """Tabela dedicada com mix energetico (% por fonte PRIMARIA) + aux bateria.

    Gera `percentuais_todas_configs.csv` com uma linha por (cenario, config).

    Conceito metodologico:
      - Fontes PRIMARIAS (as que geram exergia): FV, Eolica, Diesel.
      - Bateria eh ARMAZENAMENTO, nao fonte. Nao entra no mix; aparece como
        metricas auxiliares (capacidade instalada, throughput anual, ciclos
        equivalentes, curtailment).
      - Regra-ouro APROXIMADA: share_FV + share_EOL + share_Diesel ~
        confiabilidade_%. Pequena excedencia (<3.5 pp) ocorre em configs com
        heavy cycling pela bateria porque `energia_util` da FV/EOL conta a
        energia *produzida e aproveitada* (direta + enviada a bateria), mas a
        bateria devolve apenas eta_rt=95% do que recebe. Essas perdas
        round-trip sao contabilizadas na coluna `perdas_bat_kWh_ano`.
        Verificacao: sum(shares) - confiab_% ~= (1 - eta_rt) * throughput / E_carga * 100.

    Inclui C15 se resultado_otim for passado.
    """
    eta_rt = 0.95  # mesma constante de fontes_renovaveis.ModeloBateria
    linhas = []
    for cod, por_cfg in analises.items():
        cen = cenarios[cod]
        # Sizing padrao (mesma logica de despacho.construir_sistema_padrao)
        consumo_medio_kW = cen.consumo_anual_kWh / 8760.0
        cap_bat_padrao = max(4.0 * consumo_medio_kW, 3.5)
        pot_fv_padrao = cen.pot_fv_max_kWp
        pot_eol_padrao = 1.0

        for cfg, a in por_cfg.items():
            cod_cfg = _cfg_to_codigo(cfg)
            # Evita duplicata: C15 eh inserido explicitamente abaixo com sizing LP
            if resultado_otim is not None and cod_cfg == CODIGO_CONFIG_OTIMA:
                continue
            r = despachos[cod].get(cfg)
            E_carga = getattr(a, "energia_carga_kWh_ano", 0.0) or cen.consumo_anual_kWh or 1.0

            e_fv = a.fontes["FV"].energia_util_kWh_ano if "FV" in a.fontes else 0.0
            e_eol = a.fontes["Eolica"].energia_util_kWh_ano if "Eolica" in a.fontes else 0.0
            e_hid = a.fontes["Hidrocinetica"].energia_util_kWh_ano if "Hidrocinetica" in a.fontes else 0.0
            e_dsl = a.fontes["Diesel"].energia_util_kWh_ano if "Diesel" in a.fontes else 0.0

            # Sizing por config (valores nominais do cenario, nao-otimizados)
            kwp_fv = pot_fv_padrao if (cod_cfg in POR_CODIGO and POR_CODIGO[cod_cfg].tem_fv) else 0.0
            kwh_bat = cap_bat_padrao if (cod_cfg in POR_CODIGO and POR_CODIGO[cod_cfg].tem_bateria) else 0.0
            kw_eol = pot_eol_padrao if (cod_cfg in POR_CODIGO and POR_CODIGO[cod_cfg].tem_eolica) else 0.0
            kw_hid = 1.0 if (cod_cfg in POR_CODIGO and POR_CODIGO[cod_cfg].tem_hidro) else 0.0

            # Auxiliares da bateria (armazenamento, nao eh fonte)
            bat_throughput = getattr(r, "energia_bat_desc_kWh", 0.0) if r else 0.0
            bat_ciclos = (bat_throughput / kwh_bat) if kwh_bat > 0 else 0.0
            perdas_bat = (1.0 - eta_rt) * bat_throughput / eta_rt  # kWh/ano
            curtail_fv = getattr(r, "energia_fv_curtail_kWh", 0.0) if r else 0.0
            curtail_eol = getattr(r, "energia_eol_curtail_kWh", 0.0) if r else 0.0
            curtail_hid = getattr(r, "energia_hidro_curtail_kWh", 0.0) if r else 0.0

            linhas.append({
                "codigo_config": cod_cfg,
                "configuracao": cfg,
                "cenario": cod,
                "familia": getattr(a, "familia", 0),
                "kWp_FV": kwp_fv,
                "kWh_BAT_instalado": kwh_bat,
                "kW_EOL": kw_eol,
                "kW_HID": kw_hid,
                "E_carga_kWh_ano": E_carga,
                # Fontes PRIMARIAS (entregam exergia a carga)
                "E_FV_kWh_ano": e_fv,
                "E_EOL_kWh_ano": e_eol,
                "E_HID_kWh_ano": e_hid,
                "E_Diesel_kWh_ano": e_dsl,
                "share_FV_%": e_fv / E_carga * 100.0,
                "share_EOL_%": e_eol / E_carga * 100.0,
                "share_HID_%": e_hid / E_carga * 100.0,
                "share_Diesel_%": e_dsl / E_carga * 100.0,
                # Indicadores de atendimento
                "confiabilidade_%": getattr(a, "indice_confiabilidade_pct", 100.0),
                "deficit_kWh_ano": getattr(a, "deficit_anual_kWh", 0.0),
                # AUXILIARES da bateria (armazenamento, nao fonte)
                "bat_throughput_kWh_ano": bat_throughput,
                "bat_ciclos_equiv_ano": bat_ciclos,
                "perdas_bat_kWh_ano": perdas_bat,
                # Perdas por curtailment (renovavel excedente nao aproveitada)
                "curtailment_FV_kWh_ano": curtail_fv,
                "curtailment_EOL_kWh_ano": curtail_eol,
                "curtailment_HID_kWh_ano": curtail_hid,
            })

    # Adiciona C15 se pipeline de otimizacao foi executado
    if resultado_otim is not None:
        for cod, o in resultado_otim.otimos_por_cenario.items():
            cen = cenarios[cod]
            a = resultado_otim.analise_c15[cod]
            r = resultado_otim.despacho_c15.get(cod)
            E_carga = getattr(a, "energia_carga_kWh_ano", 0.0) or cen.consumo_anual_kWh or 1.0
            e_fv = a.fontes["FV"].energia_util_kWh_ano if "FV" in a.fontes else 0.0
            e_eol = a.fontes["Eolica"].energia_util_kWh_ano if "Eolica" in a.fontes else 0.0
            e_hid = a.fontes["Hidrocinetica"].energia_util_kWh_ano if "Hidrocinetica" in a.fontes else 0.0
            e_dsl = a.fontes["Diesel"].energia_util_kWh_ano if "Diesel" in a.fontes else 0.0

            bat_throughput = getattr(r, "energia_bat_desc_kWh", 0.0) if r else 0.0
            bat_ciclos = (bat_throughput / o.kWh_BAT) if o.kWh_BAT > 0 else 0.0
            perdas_bat = (1.0 - eta_rt) * bat_throughput / eta_rt
            curtail_fv = getattr(r, "energia_fv_curtail_kWh", 0.0) if r else 0.0
            curtail_eol = getattr(r, "energia_eol_curtail_kWh", 0.0) if r else 0.0
            curtail_hid = getattr(r, "energia_hidro_curtail_kWh", 0.0) if r else 0.0

            linhas.append({
                "codigo_config": CODIGO_CONFIG_OTIMA,
                "configuracao": NOME_CONFIG_OTIMA,
                "cenario": cod,
                "familia": 4,
                "kWp_FV": o.kWp_FV,
                "kWh_BAT_instalado": o.kWh_BAT,
                "kW_EOL": o.kW_EOL,
                "kW_HID": getattr(o, "kW_HID", 0.0),
                "E_carga_kWh_ano": E_carga,
                "E_FV_kWh_ano": e_fv,
                "E_EOL_kWh_ano": e_eol,
                "E_HID_kWh_ano": e_hid,
                "E_Diesel_kWh_ano": e_dsl,
                "share_FV_%": e_fv / E_carga * 100.0,
                "share_EOL_%": e_eol / E_carga * 100.0,
                "share_HID_%": e_hid / E_carga * 100.0,
                "share_Diesel_%": e_dsl / E_carga * 100.0,
                "confiabilidade_%": getattr(a, "indice_confiabilidade_pct", 100.0),
                "deficit_kWh_ano": getattr(a, "deficit_anual_kWh", 0.0),
                "bat_throughput_kWh_ano": bat_throughput,
                "bat_ciclos_equiv_ano": bat_ciclos,
                "perdas_bat_kWh_ano": perdas_bat,
                "curtailment_FV_kWh_ano": curtail_fv,
                "curtailment_EOL_kWh_ano": curtail_eol,
                "curtailment_HID_kWh_ano": curtail_hid,
            })

    df = pd.DataFrame(linhas)
    # Ordenar por cenario depois por codigo (C1, C2, ..., C30, OTIMO).
    # OTIMO (sentinela da solucao LP) nao bate o padrao C\d+ - colocar
    # no final (ordem = 999).
    extraido = df["codigo_config"].str.extract(r"C(\d+)")
    df["_ordem_codigo"] = extraido[0].fillna("999").astype(int)
    df = df.sort_values(["cenario", "_ordem_codigo"]).drop(columns="_ordem_codigo").reset_index(drop=True)
    df.to_csv(os.path.join(base_dir, DIR_TABELAS,
                           "percentuais_todas_configs.csv"), index=False)
    return df


def salvar_tabela_otimizacao(resultado_otim, base_dir: str) -> pd.DataFrame:
    """Tabela com o dimensionamento otimo (C15) por cenario."""
    linhas = []
    for cod, o in resultado_otim.otimos_por_cenario.items():
        a = resultado_otim.analise_c15[cod]
        r = resultado_otim.despacho_c15[cod]
        df = resultado_otim.projecao_c15[cod]
        linhas.append({
            "cenario": cod,
            "codigo_config": CODIGO_CONFIG_OTIMA,
            "config_equivalente": getattr(o, "config_equivalente", ""),
            "config_equivalente_nome": getattr(o, "config_equivalente_nome", ""),
            "horizonte_anos": o.horizonte_anos,
            "kWp_FV_otimo": o.kWp_FV,
            "kWh_BAT_otimo": o.kWh_BAT,
            "kW_EOL_otimo": o.kW_EOL,
            "kW_HID_otimo": getattr(o, "kW_HID", 0.0),
            "horas_diesel_ano_otimo": o.horas_diesel_ano,
            "E_diesel_kWh_LP": o.E_diesel_kWh,
            "CAPEX_R": o.CAPEX_otimo_R,
            "custo_anual_LP_R": o.custo_anual_otimo_R,
            "c_ex_LP_R_kWh": o.c_ex_implicito_R_kWh,
            "fracao_renovavel_LP": o.fracao_renovavel_lp,
            # Mix LP (fontes primarias) + bateria como auxiliar
            "share_FV_%": getattr(o, "share_fv_pct", 0.0),
            "share_EOL_%": getattr(o, "share_eol_pct", 0.0),
            "share_HID_%": getattr(o, "share_hid_pct", 0.0),
            "share_Diesel_%": getattr(o, "share_diesel_pct", 0.0),
            "bat_throughput_kWh_ano_LP": getattr(o, "share_bat_pct", 0.0) * a.energia_carga_kWh_ano / 100.0,
            "bat_ciclos_equiv_ano_LP": (
                (getattr(o, "share_bat_pct", 0.0) * a.energia_carga_kWh_ano / 100.0) / o.kWh_BAT
                if o.kWh_BAT > 0 else 0.0
            ),
            "c_ex_pos_otimo_R_kWh": a.custo_exergia_global_R_por_kWh,
            "eta_ex_pos_otimo": a.eficiencia_exergetica_global,
            "LCOE_pos_otimo_R_kWh": a.LCOE_R_por_kWh,
            "fracao_renovavel_real": r.fracao_renovavel,
            "confiabilidade_pct": getattr(a, "indice_confiabilidade_pct", 100.0),
            "deficit_anual_kWh": getattr(a, "deficit_anual_kWh", 0.0),
            "CO2_ton_ano": a.co2_emitido_ton_ano,
            "VPL_R": df.attrs.get("VPL_final"),
            "payback_simples_anos": df.attrs.get("payback_simples"),
            "payback_descontado_anos": df.attrs.get("payback_descontado"),
            "estrategia_despacho": df.attrs.get("estrategia_despacho", "?"),
        })
    df_out = pd.DataFrame(linhas)
    df_out.to_csv(os.path.join(base_dir, DIR_TABELAS, "tabela_otimizacao.csv"),
                  index=False)
    return df_out


def salvar_tabela_sensibilidade_horizonte(resultado_otim, base_dir: str) -> pd.DataFrame:
    """Salva a tabela de sensibilidade temporal 10/15/25 a."""
    df = resultado_otim.tabela_sensibilidade.copy()
    df.to_csv(os.path.join(base_dir, DIR_TABELAS,
                           "tabela_sensibilidade_horizonte.csv"), index=False)
    return df


def figura_confiabilidade(resumo: pd.DataFrame, base_dir: str) -> str:
    """Heatmap: confiabilidade (%) por configuracao x cenario.

    Linhas = codigos C1..C15, Colunas = cenarios. Celulas coloridas de
    vermelho (baixa) a verde (alta).
    """
    df = resumo.copy()
    if "codigo_config" not in df.columns:
        df["codigo_config"] = df["configuracao"].apply(_cfg_to_codigo)
    df["codigo_config"] = df["codigo_config"].fillna("").astype(str)
    conf_col = "confiabilidade_pct" if "confiabilidade_pct" in df.columns else None
    if conf_col is None:
        # Fallback: calcula a partir de fracao_renovavel + 1 (nao disponivel)
        return ""

    pivot = df.pivot(index="codigo_config", columns="cenario", values=conf_col)
    # Ordena pelo numero do codigo
    def _ord(k):
        try:
            return int(k[1:])
        except (ValueError, IndexError):
            return 999
    pivot = pivot.reindex(sorted(pivot.index, key=_ord))

    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(pivot.index) + 1.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=0, vmax=100)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if pd.isna(v):
                continue
            cor_txt = "white" if v < 50 else "black"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color=cor_txt, fontsize=8)
    fig.colorbar(im, ax=ax, label="Confiabilidade (%)")
    ax.set_title("Indice de confiabilidade por configuracao x cenario")
    ax.set_xlabel("Cenario")
    ax.set_ylabel("Codigo")
    caminho = os.path.join(base_dir, DIR_FIGURAS, "fig_confiabilidade.png")
    _fechar(fig, caminho)
    return caminho


def figura_familias_comparativo(resumo: pd.DataFrame, base_dir: str) -> str:
    """Grafico comparativo agregado por familia: c_ex global e eta_ex.

    Para cada familia (1 cinza, 2 azul, 3 verde, 4 dourado) mostra a mediana
    de c_ex e eta_ex por cenario. Familia 3 inclui configs sem diesel (com
    confiabilidade < 100%).
    """
    df = resumo.copy()
    if "familia" not in df.columns or df["familia"].fillna(0).sum() == 0:
        df["familia"] = df["configuracao"].apply(
            lambda x: familia_de(_cfg_to_codigo(x)) if _cfg_to_codigo(x) in POR_CODIGO else 0)

    cenarios = sorted(df["cenario"].unique())
    familias = sorted([f for f in df["familia"].unique() if f > 0])
    cores_fam = {1: COR_FAMILIA_1, 2: "#2171b5", 3: "#41ab5d", 4: COR_FAMILIA_4}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # c_ex global
    x = np.arange(len(cenarios))
    w = 0.8 / max(len(familias), 1)
    for i, fam in enumerate(familias):
        med_cex = [df[(df["cenario"] == c) & (df["familia"] == fam)]["c_ex_global_R_kWh"].median()
                   for c in cenarios]
        axes[0].bar(x + (i - (len(familias) - 1) / 2) * w, med_cex, w,
                    label=f"Familia {fam}", color=cores_fam.get(fam, "#888"),
                    edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cenarios)
    axes[0].set_xlabel("Cenario")
    axes[0].set_ylabel("$c_{ex}$ global mediana (R$/kWh_{ex})$")
    axes[0].set_title("Custo exergetico por familia")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # eta_ex global
    for i, fam in enumerate(familias):
        med_eta = [df[(df["cenario"] == c) & (df["familia"] == fam)]["eta_ex_global"].median() * 100
                   for c in cenarios]
        axes[1].bar(x + (i - (len(familias) - 1) / 2) * w, med_eta, w,
                    label=f"Familia {fam}", color=cores_fam.get(fam, "#888"),
                    edgecolor="black", linewidth=0.4)
    axes[1].set_xticks(x); axes[1].set_xticklabels(cenarios)
    axes[1].set_xlabel("Cenario")
    axes[1].set_ylabel("$\\eta_{ex}$ global mediana (%)")
    axes[1].set_title("Eficiencia exergetica por familia")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Comparativo por familia de configuracoes", fontsize=12)
    caminho = os.path.join(base_dir, DIR_FIGURAS, "fig_familias_comparativo.png")
    _fechar(fig, caminho)
    return caminho


def figura_otimizacao(resultado_otim, resumo: pd.DataFrame, base_dir: str) -> str:
    """Plota dimensionamento otimo (C15) e comparacao c_ex C15 vs C1..C14.

    Painel esquerdo: barras kWp FV, kWh BAT, kW EOL e h_dsl por cenario.
    Painel direito: c_ex_global de C15 vs diesel puro (C1) vs melhor C1..C14.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cods = list(resultado_otim.otimos_por_cenario.keys())
    fvs = [resultado_otim.otimos_por_cenario[c].kWp_FV for c in cods]
    bats = [resultado_otim.otimos_por_cenario[c].kWh_BAT for c in cods]
    eols = [resultado_otim.otimos_por_cenario[c].kW_EOL for c in cods]
    h_dsls = [resultado_otim.otimos_por_cenario[c].horas_diesel_ano for c in cods]
    x = np.arange(len(cods))
    w = 0.2
    ax1.bar(x - 1.5 * w, fvs, w, label="FV (kWp)", color="#f2b44f", edgecolor="black", linewidth=0.4)
    ax1.bar(x - 0.5 * w, bats, w, label="BAT (kWh)", color="#6bbf59", edgecolor="black", linewidth=0.4)
    ax1.bar(x + 0.5 * w, eols, w, label="EOL (kW)", color="#4fa3d8", edgecolor="black", linewidth=0.4)
    ax1.bar(x + 1.5 * w, [h / 100 for h in h_dsls], w, label="h_DSL/100",
            color="#8a8a8a", edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels(cods)
    ax1.set_xlabel("Cenario")
    ax1.set_ylabel("Capacidade otima")
    ax1.set_title("Dimensionamento otimo (C15) por cenario")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    c_ex_c15 = [resultado_otim.analise_c15[c].custo_exergia_global_R_por_kWh for c in cods]
    c_ex_melhor = []
    c_ex_pior = []   # C1 diesel puro
    for c in cods:
        sub = resumo[resumo["cenario"] == c]
        # C1 (diesel puro) como referencia "pior"
        c1_row = sub[sub.get("codigo_config", pd.Series([])).eq("C1")]
        c_ex_pior.append(float(c1_row["c_ex_global_R_kWh"].iloc[0])
                         if not c1_row.empty else float(sub["c_ex_global_R_kWh"].max()))
        # Melhor entre C1..C14 (sem considerar configs com deficit alto)
        sub_ok = sub
        if "confiabilidade_pct" in sub.columns:
            sub_ok = sub[sub["confiabilidade_pct"] >= 95]
            if sub_ok.empty:
                sub_ok = sub
        c_ex_melhor.append(float(sub_ok["c_ex_global_R_kWh"].min())
                           if not sub_ok.empty else 0.0)
    ax2.bar(x - w, c_ex_pior, w, label="C1 (diesel puro)", color=COR_FAMILIA_1,
            edgecolor="black", linewidth=0.4)
    ax2.bar(x, c_ex_melhor, w, label="Melhor C1..C14 (confiab>=95%)",
            color="#2171b5", edgecolor="black", linewidth=0.4)
    ax2.bar(x + w, c_ex_c15, w, label="C15 (otima LP)", color=COR_FAMILIA_4,
            edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x); ax2.set_xticklabels(cods)
    ax2.set_xlabel("Cenario")
    ax2.set_ylabel("$c_{ex}$ (R$/kWh_{ex}$)")
    ax2.set_title("Custo exergetico: C15 vs discretas")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    caminho = os.path.join(base_dir, DIR_FIGURAS, "fig_otimizacao.png")
    _fechar(fig, caminho)
    return caminho


def figura_sensibilidade_horizonte(resultado_otim, base_dir: str) -> str:
    """Grafico: kWp_FV, kWh_BAT e c_ex implicito em funcao do horizonte 10/15/25 a."""
    df = resultado_otim.tabela_sensibilidade
    cods = df["cenario"].unique()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for i, campo, ylabel in [
        (0, "kWp_FV_otimo", "FV otima (kWp)"),
        (1, "kWh_BAT_otimo", "Bateria otima (kWh)"),
        (2, "c_ex_implicito_R_kWh", "$c_{ex}$ implicito (R$/kWh)"),
    ]:
        for c in cods:
            sub = df[df["cenario"] == c]
            axes[i].plot(sub["horizonte_anos"], sub[campo], "o-", lw=1.8,
                         label=f"Cenario {c}")
        axes[i].set_xlabel("Horizonte (anos)")
        axes[i].set_ylabel(ylabel)
        axes[i].grid(alpha=0.3)
        axes[i].legend()
    fig.suptitle("Sensibilidade temporal do dimensionamento otimo", fontsize=11)
    caminho = os.path.join(base_dir, DIR_FIGURAS, "fig_sensibilidade_horizonte.png")
    _fechar(fig, caminho)
    return caminho


def figura_composicao_custos(
    analises_cen: Dict[str, AnaliseExergoEconomicaHibrido],
    cod: str, base_dir: str,
) -> str:
    cfgs = list(analises_cen.keys())
    anuidade = np.array([a.anuidade_total_R for a in analises_cen.values()])
    om = np.array([a.om_total_R for a in analises_cen.values()])
    comb = np.array([a.combustivel_total_R for a in analises_cen.values()])
    amb = np.array([a.ambiental_total_R for a in analises_cen.values()])

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(cfgs))
    ax.bar(x, anuidade / 1000, label="CAPEX anualizado", color="#4fa3d8")
    ax.bar(x, om / 1000, bottom=anuidade / 1000, label="O&M", color="#6bbf59")
    ax.bar(x, comb / 1000, bottom=(anuidade + om) / 1000,
           label="Combustivel", color="#f2b44f")
    ax.bar(x, amb / 1000, bottom=(anuidade + om + comb) / 1000,
           label="Ambiental", color="#c96b6b")
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs, rotation=20, ha="right")
    ax.set_ylabel("Custo anual (R$ mil)")
    ax.set_title(f"Composicao do custo anual — Cenario {cod}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    caminho = os.path.join(base_dir, DIR_FIGURAS, f"composicao_custos_{cod}.png")
    _fechar(fig, caminho)
    return caminho


# NOTA: o antigo  gerar_relatorio_pdf  foi removido. O PDF unico do projeto
# (metodologia_completa.pdf, com legendas explicativas e 3 capitulos completos)
# e gerado por  src/gerar_pdf_metodologia.py , chamado pelo main.py ao final
# do pipeline.


# ---------------------------------------------------------------------------
# Helper de alto nivel
# ---------------------------------------------------------------------------
def gerar_todos_relatorios(
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    projecoes: Dict[str, Dict[str, pd.DataFrame]],
    cenarios: Dict[str, Cenario],
    base_dir: str,
    dia_despacho_plot: int = 180,
    resultado_otim=None,
) -> Dict[str, str]:
    _ensure_dirs(base_dir)

    # Injeta C15 (configuracao otima) em resultados/analises/projecoes se houver
    if resultado_otim is not None:
        chave_c15 = CODIGO_CONFIG_OTIMA
        for cod in cenarios:
            if cod in resultado_otim.otimos_por_cenario:
                resultados[cod][chave_c15] = resultado_otim.despacho_c15[cod]
                analises[cod][chave_c15] = resultado_otim.analise_c15[cod]
                projecoes[cod][chave_c15] = resultado_otim.projecao_c15[cod]

    salvar_tabelas_despacho(resultados, base_dir)
    salvar_tabelas_exergoeconomia(analises, base_dir)
    salvar_tabelas_projecao(projecoes, base_dir)
    resumo = salvar_resumo_global(analises, projecoes, resultados, base_dir)
    salvar_tabela_exergoeconomica_comparativa(analises, projecoes, base_dir)
    salvar_tabela_percentuais_configs(analises, resultados, cenarios, base_dir,
                                      resultado_otim=resultado_otim)

    tabela_otim_path = None
    tabela_sens_path = None
    if resultado_otim is not None:
        salvar_tabela_otimizacao(resultado_otim, base_dir)
        salvar_tabela_sensibilidade_horizonte(resultado_otim, base_dir)
        figura_otimizacao(resultado_otim, resumo, base_dir)
        figura_sensibilidade_horizonte(resultado_otim, base_dir)
        tabela_otim_path = os.path.join(base_dir, DIR_TABELAS, "tabela_otimizacao.csv")
        tabela_sens_path = os.path.join(base_dir, DIR_TABELAS,
                                        "tabela_sensibilidade_horizonte.csv")

    # Determina horizonte para rotulos
    h_anos = int(resumo["horizonte_anos"].iloc[0]) if "horizonte_anos" in resumo.columns else 15
    vpl_col = f"VPL_{h_anos}a_R"
    co2_col = f"CO2_{h_anos}a_ton"

    # Comparativos financeiros
    figura_comparativa_barras(resumo, "LCOE_ano1_R_kWh", "LCOE (R$/kWh)",
                              "LCOE por configuracao", base_dir, "comparativo_LCOE.png")
    figura_comparativa_barras(resumo, "c_ex_global_R_kWh", "$c_{ex}$ global (R$/kWh_{ex}$)",
                              "Custo exergetico global por configuracao",
                              base_dir, "comparativo_cex.png")
    if vpl_col in resumo.columns:
        figura_comparativa_barras(resumo, vpl_col, f"VPL {h_anos} anos (R$ mil)",
                                  f"VPL {h_anos} anos (baseline = diesel puro)",
                                  base_dir, "comparativo_VPL.png", escala=1 / 1000)
    figura_comparativa_barras(resumo, "fracao_renovavel", "Fracao renovavel (%)",
                              "Penetracao renovavel", base_dir,
                              "comparativo_renov.png", escala=100)
    if co2_col in resumo.columns:
        figura_comparativa_barras(resumo, co2_col, f"CO2 {h_anos} anos (ton)",
                                  "Emissoes CO2 acumuladas", base_dir,
                                  "comparativo_CO2.png")
    figura_comparativa_barras(resumo, "eta_ex_global", "$\\eta_{ex}$ global (%)",
                              "Eficiencia exergetica global", base_dir,
                              "comparativo_eta_ex.png", escala=100)

    # Novos comparativos globais (15 configs)
    figura_confiabilidade(resumo, base_dir)
    figura_familias_comparativo(resumo, base_dir)

    # Por cenario: grafico de despacho apenas para as 4 configs de referencia
    configs_despacho_plot = {"C1", "C8", "C14", CODIGO_CONFIG_OTIMA}
    for cod, por_cfg in resultados.items():
        cen = cenarios[cod]
        for cfg, r in por_cfg.items():
            cod_cfg = _cfg_to_codigo(cfg)
            if cod_cfg in configs_despacho_plot:
                figura_despacho_dia(r, cen, cfg, dia_despacho_plot, base_dir)
        figura_projecao_VPL(projecoes[cod], cod, base_dir)
        figura_projecao_LCOE(projecoes[cod], cod, base_dir)
        figura_composicao_custos(analises[cod], cod, base_dir)
        figura_cex_por_fonte(analises[cod], cod, base_dir)
        figura_fator_custo_e_destruicao(analises[cod], cod, base_dir)

    # PDF unico (metodologia_completa.pdf) e gerado pelo
    # gerar_pdf_metodologia.py — chamado pelo main.py ao final do pipeline.
    saidas = {"resumo_csv": os.path.join(base_dir, DIR_TABELAS, "resumo_global.csv"),
              "tabela_exergo_csv": os.path.join(base_dir, DIR_TABELAS,
                                                "tabela_exergoeconomica_comparativa.csv")}
    if tabela_otim_path:
        saidas["tabela_otim_csv"] = tabela_otim_path
        saidas["tabela_sens_csv"] = tabela_sens_path
    return saidas
