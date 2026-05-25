"""
exergoeconomia_extensoes.py — Analises adicionais do SPECO (Capitulo 2).

Contem 2 estudos visuais que complementam relatorios.py:

  1. SANKEY DE EXERGIA: diagrama de fluxos da fonte (sol + diesel) ate
     a carga util, com larguras proporcionais aos kW exergeticos. Mostra
     visualmente onde a exergia se concentra e onde se perde.

  2. CUSTO EXERGETICO ACUMULADO (c_p,k): custo especifico de exergia
     (R$/kWh_ex) de cada produto intermediario do sistema (FV direto,
     FV via bateria, Diesel, ate a carga). Mostra que energia da bateria
     vem mais cara que FV direta — e por que.

Saidas: 2 figuras PNG por cenario + 1 CSV.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from despacho import ResultadoDespacho
from exergoeconomia import AnaliseExergoEconomicaHibrido


# ===========================================================================
# 1. SANKEY DE EXERGIA — fluxos do sistema hibrido
# ===========================================================================
def _sankey_box(ax, x, y, w, h, label, valor_kW, cor, fontsize=9):
    """Desenha uma caixa rotulada para um no do Sankey."""
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005",
        linewidth=1.2, edgecolor="black", facecolor=cor, alpha=0.85,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.65, label,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color="white")
    ax.text(x + w / 2, y + h * 0.30, f"{valor_kW:.1f} kW",
            ha="center", va="center", fontsize=fontsize - 1,
            color="white")


def _sankey_flow(ax, x0, y0, x1, y1, w0, w1, cor, alpha=0.55):
    """Desenha um fluxo trapezoidal entre dois nos (largura ~ exergia)."""
    # Cria um polígono em forma de fita com curvatura suave
    n = 20
    t = np.linspace(0, 1, n)
    # Curvas Bezier-like (cubic interpolation)
    s = 3 * t ** 2 - 2 * t ** 3
    xs = x0 + (x1 - x0) * t
    ys_top = y0 + w0 / 2 + (y1 + w1 / 2 - y0 - w0 / 2) * s
    ys_bot = y0 - w0 / 2 + (y1 - w1 / 2 - y0 + w0 / 2) * s
    poly = np.concatenate([np.column_stack([xs, ys_top]),
                           np.column_stack([xs[::-1], ys_bot[::-1]])])
    ax.fill(poly[:, 0], poly[:, 1], color=cor, alpha=alpha,
            edgecolor=cor, linewidth=0.5)


def gerar_sankey_exergia(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
    config: str = "OTIMO",
    verbose: bool = True,
) -> Dict[str, str]:
    """Gera 1 diagrama de Sankey por cenario para a configuracao otima
    (default: C15 = FV+BAT). Largura dos fluxos ~ exergia em kW.

    Saidas: outputs/figuras/fig_sankey_exergia_{cen}.png
    """
    if verbose:
        print(f"  [sankey] gerando diagramas para configuracao {config}...")

    out_paths = {}
    for cod_cen, por_cfg in analises.items():
        # Encontra a chave da configuracao desejada
        cfg_key = None
        for k in por_cfg.keys():
            a = por_cfg[k]
            if getattr(a, "codigo_config", "") == config:
                cfg_key = k
                break
        if cfg_key is None:
            cfg_key = list(por_cfg.keys())[-1]  # fallback ultima config
        a = por_cfg[cfg_key]
        r = resultados[cod_cen][cfg_key]

        # === Extrai fluxos exergeticos ===
        # (As fontes individuais sao acessadas diretamente nos blocos
        # por componente; nao precisamos extrair antes.)

        # Energia anual (kWh) — usa os totais agregados do ResultadoDespacho
        E_carga_kWh = r.energia_carga_kWh
        E_fv_total = r.energia_fv_util_kWh + r.energia_fv_curtail_kWh
        # Aproximacao: FV direto = FV util - FV que carrega bateria
        # Como nao temos a quebra exata, assumimos que FV direto = FV util - bat_carga
        # (que e razoavel quando a bateria so e carregada por FV)
        E_bat_in = r.energia_bat_carga_kWh
        E_bat_out = r.energia_bat_desc_kWh
        E_fv_dir = max(r.energia_fv_util_kWh - E_bat_in, 0)
        E_dsl = r.energia_diesel_kWh
        # E_eol nao usado nesta funcao (a entrada eolica fica encapsulada
        # nos calculos abaixo via P_carga)

        # Converte energia anual (kWh) para potencia media (kW): /8760
        H = 8760.0
        P_carga = E_carga_kWh / H
        P_fv_dir = E_fv_dir / H
        P_fv_total = E_fv_total / H
        P_dsl = E_dsl / H
        P_bat_out = E_bat_out / H
        P_bat_in = E_bat_in / H
        P_fv_para_bat = max(P_fv_total - P_fv_dir, 0)  # FV que vai pra bat
        P_bat_perdas = max(P_bat_in - P_bat_out, 0)
        # P_eol e P_fv_curtailment nao sao usados no calculo SPECO atual
        # (mantidos como conceito mas suprimidos para nao gerar avisos)

        # Diesel: chemical exergy ≈ kWh combustivel ~ kWh eletrico / eta_dsl
        eta_dsl = 0.36  # eficiencia eletrica do diesel
        P_diesel_quim = P_dsl / eta_dsl if P_dsl > 0 else 0
        P_diesel_perdas = P_diesel_quim - P_dsl

        # Sol: irradiacao incidente ~ kWh FV / eta_fv
        eta_fv_pico = 0.18
        P_sol = P_fv_total / eta_fv_pico if P_fv_total > 0 else 0
        P_sol_perdas = P_sol - P_fv_total

        # === Construir o Sankey ===
        fig, ax = plt.subplots(figsize=(13, 7))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        # Escala (largura dos fluxos)
        max_kW = max(P_sol, P_diesel_quim, P_carga, 1e-3)
        escala = 12.0 / max_kW  # largura maxima 12 unidades de plot

        # === Layer 0 (entrada): Sol + Diesel quimico ===
        x_in = 5
        # Sol
        h_sol = max(8, escala * P_sol * 1.5)
        y_sol = 70
        _sankey_box(ax, x_in, y_sol, 12, h_sol, "SOL", P_sol, "#f9a825")
        # Diesel quimico
        h_dsl = max(8, escala * P_diesel_quim * 1.5)
        y_dsl = 30
        _sankey_box(ax, x_in, y_dsl, 12, h_dsl, "DIESEL\n(quimico)", P_diesel_quim, "#5d4037")

        # === Layer 1 (conversores): FV + Motor ===
        x_conv = 35
        # FV
        h_fv = max(6, escala * P_fv_total * 1.5)
        y_fv = 75
        _sankey_box(ax, x_conv, y_fv, 12, h_fv, "FV", P_fv_total, "#fbc02d")
        # Motor
        h_mot = max(6, escala * P_dsl * 1.5)
        y_mot = 35
        _sankey_box(ax, x_conv, y_mot, 12, h_mot, "Motor\n(eletrico)", P_dsl, "#6d4c41")

        # Fluxo Sol -> FV
        if P_sol > 0:
            _sankey_flow(ax, x_in + 12, y_sol + h_sol / 2,
                         x_conv, y_fv + h_fv / 2,
                         escala * P_sol, escala * P_fv_total, "#f9a825")
            # Perda solar (fora do FV) — pequeno fluxo descendente
            ax.annotate(f"Perda solar\n{P_sol_perdas:.1f} kW",
                        xy=(x_conv - 1, y_sol + h_sol / 2 - escala * P_sol / 2),
                        fontsize=7, color="#666666", ha="center")

        # Fluxo Diesel quim -> Motor
        if P_diesel_quim > 0:
            _sankey_flow(ax, x_in + 12, y_dsl + h_dsl / 2,
                         x_conv, y_mot + h_mot / 2,
                         escala * P_diesel_quim, escala * P_dsl, "#5d4037")
            ax.annotate(f"Calor escape\n+ atrito\n{P_diesel_perdas:.1f} kW",
                        xy=(x_conv - 1, y_dsl + h_dsl / 2 - escala * P_diesel_quim / 2),
                        fontsize=7, color="#666666", ha="center")

        # === Layer 2 (intermediario): Bateria ===
        x_bat = 65
        h_bat = max(6, escala * P_bat_out * 1.8)
        y_bat = 50
        if P_bat_out > 0.1:
            _sankey_box(ax, x_bat, y_bat, 12, h_bat,
                        "Bateria", P_bat_out, "#7e57c2")

            # Fluxo FV -> Bateria
            if P_fv_para_bat > 0:
                _sankey_flow(ax, x_conv + 12, y_fv + h_fv / 2 - escala * P_fv_para_bat / 2,
                             x_bat, y_bat + h_bat / 2,
                             escala * P_fv_para_bat, escala * P_bat_out, "#fbc02d")
                if P_bat_perdas > 0:
                    ax.annotate(f"Round-trip\n{P_bat_perdas:.2f} kW",
                                xy=(x_bat - 2, y_bat + h_bat * 1.1),
                                fontsize=7, color="#666666")

        # === Layer 3 (saida): Carga ===
        x_carga = 88
        h_carga = max(6, escala * P_carga * 1.5)
        y_carga = 45
        _sankey_box(ax, x_carga, y_carga, 10, h_carga,
                    "CARGA", P_carga, "#2e7d32")

        # Fluxo FV direto -> Carga
        if P_fv_dir > 0:
            _sankey_flow(ax, x_conv + 12, y_fv + h_fv / 2,
                         x_carga, y_carga + h_carga * 0.8,
                         escala * P_fv_dir, escala * P_fv_dir, "#fbc02d")

        # Fluxo Bateria -> Carga
        if P_bat_out > 0.1:
            _sankey_flow(ax, x_bat + 12, y_bat + h_bat / 2,
                         x_carga, y_carga + h_carga * 0.5,
                         escala * P_bat_out, escala * P_bat_out, "#7e57c2")

        # Fluxo Diesel eletrico -> Carga
        if P_dsl > 0:
            _sankey_flow(ax, x_conv + 12, y_mot + h_mot / 2,
                         x_carga, y_carga + h_carga * 0.2,
                         escala * P_dsl, escala * P_dsl, "#6d4c41")

        # Titulo + sumario
        eta_global = a.eficiencia_exergetica_global * 100
        c_ex = a.custo_exergia_global_R_por_kWh
        fr = r.fracao_renovavel * 100
        title = (f"Sankey exergetico — Cenario {cod_cen} | Configuracao {cfg_key}\n"
                 f"eta_ex global = {eta_global:.1f}%  |  "
                 f"c_ex = {c_ex:.3f} R$/kWh_ex  |  "
                 f"fracao renov. = {fr:.1f}%")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=15)

        # Legenda das cores
        legenda = [
            mpatches.Patch(color="#f9a825", label="Solar"),
            mpatches.Patch(color="#fbc02d", label="FV (eletrico)"),
            mpatches.Patch(color="#5d4037", label="Diesel quimico"),
            mpatches.Patch(color="#6d4c41", label="Diesel eletrico"),
            mpatches.Patch(color="#7e57c2", label="Bateria"),
            mpatches.Patch(color="#2e7d32", label="Carga atendida"),
        ]
        ax.legend(handles=legenda, loc="lower center",
                  bbox_to_anchor=(0.5, -0.05), ncol=6, fontsize=9, frameon=False)

        plt.tight_layout()
        out_path = Path(base_dir) / f"outputs/figuras/fig_sankey_exergia_{cod_cen}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        out_paths[cod_cen] = str(out_path)
        if verbose:
            print(f"    Cenario {cod_cen}: P_carga={P_carga:.1f} kW  "
                  f"P_FV={P_fv_total:.1f} kW  P_DSL={P_dsl:.2f} kW  "
                  f"P_BAT={P_bat_out:.2f} kW")

    if verbose:
        print(f"  [sankey] OK -> {len(out_paths)} figuras")
    return out_paths


# ===========================================================================
# 2. CUSTO EXERGETICO ACUMULADO (c_p,k)
# ===========================================================================
def gerar_custo_exergetico_acumulado(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
    config: str = "OTIMO",
    verbose: bool = True,
) -> pd.DataFrame:
    """Gera grafico c_p,k = custo especifico de exergia (R$/kWh_ex) de
    cada produto intermediario, para a configuracao otima dos 3 cenarios.

    Calcula:
      c_p_FV     = R$ FV / kWh_FV_ex                       (cost per FV exergy)
      c_p_FV_dir = c_p_FV                                  (custo da exergia FV consumida diretamente)
      c_p_BAT    = (R$ FV_consumido_pela_BAT + R$ BAT) / kWh_BAT_ex_out
      c_p_DSL    = R$ Diesel / kWh_DSL_ex
      c_p_carga  = c_ex global

    Saidas: outputs/figuras/fig_custo_exergetico_acumulado.png
            outputs/tabelas/custo_exergetico_acumulado.csv
    """
    if verbose:
        print(f"  [c_p,k] computando custos especificos para {config}...")

    rows = []
    for cod_cen, por_cfg in analises.items():
        # Encontra a configuracao desejada
        cfg_key = None
        for k in por_cfg.keys():
            a = por_cfg[k]
            if getattr(a, "codigo_config", "") == config:
                cfg_key = k
                break
        if cfg_key is None:
            cfg_key = list(por_cfg.keys())[-1]
        a = por_cfg[cfg_key]
        r = resultados[cod_cen][cfg_key]

        E_fv_total = r.energia_fv_util_kWh + r.energia_fv_curtail_kWh
        E_bat_in = r.energia_bat_carga_kWh
        E_bat_out = r.energia_bat_desc_kWh
        E_fv_dir = max(r.energia_fv_util_kWh - E_bat_in, 0)
        E_dsl = r.energia_diesel_kWh
        E_carga = r.energia_carga_kWh

        fv = a.fontes.get("FV", None)
        bat = a.fontes.get("Bateria", None)
        dsl = a.fontes.get("Diesel", None)

        # c_p_FV (R$/kWh_ex)
        c_fv = fv.custo_exergia_R_por_kWh if (fv and fv.exergia_util_kWh_ano > 0) else 0
        # c_p_DSL
        c_dsl = dsl.custo_exergia_R_por_kWh if (dsl and dsl.exergia_util_kWh_ano > 0) else 0
        # c_p_BAT (custo do FV consumido pela BAT + custo CAPEX/O&M da BAT)
        if bat and bat.exergia_util_kWh_ano > 0 and E_bat_in > 0:
            # Energia FV que entrou na bateria (anual)
            E_fv_para_bat = max(E_fv_total - E_fv_dir, 0)
            R_fv_consumido_pela_bat = c_fv * E_fv_para_bat
            R_bat_total = (bat.capex_anualizado_R + bat.om_anual_R)
            c_bat = (R_fv_consumido_pela_bat + R_bat_total) / E_bat_out
        else:
            c_bat = 0
        # c_p_carga (sistema todo) = c_ex global
        c_carga = a.custo_exergia_global_R_por_kWh

        rows.append({
            "cenario": cod_cen,
            "configuracao": cfg_key,
            "c_p_FV_direto": c_fv,
            "c_p_BAT": c_bat,
            "c_p_DSL": c_dsl,
            "c_p_carga_global": c_carga,
            "share_FV_direto_pct": E_fv_dir / E_carga * 100 if E_carga > 0 else 0,
            "share_BAT_pct": E_bat_out / E_carga * 100 if E_carga > 0 else 0,
            "share_DSL_pct": E_dsl / E_carga * 100 if E_carga > 0 else 0,
        })

    df = pd.DataFrame(rows)
    csv_path = Path(base_dir) / "outputs/tabelas/custo_exergetico_acumulado.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # === Figura ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # (1) Custos especificos por produto (barras agrupadas)
    cenarios = df["cenario"].tolist()
    x_pos = np.arange(len(cenarios))
    largura = 0.20
    cores = {"FV direto": "#fbc02d", "BAT": "#7e57c2",
             "Diesel": "#6d4c41", "Sistema (carga)": "#2e7d32"}

    series = [
        ("FV direto", df["c_p_FV_direto"]),
        ("BAT", df["c_p_BAT"]),
        ("Diesel", df["c_p_DSL"]),
        ("Sistema (carga)", df["c_p_carga_global"]),
    ]
    for i, (label, valores) in enumerate(series):
        offset = (i - 1.5) * largura
        axes[0].bar(x_pos + offset, valores, largura,
                    label=label, color=cores[label],
                    edgecolor="black", linewidth=0.5)
        # Valores em cima das barras
        for j, v in enumerate(valores):
            if v > 0:
                axes[0].text(x_pos[j] + offset, v + 0.02,
                             f"{v:.2f}", ha="center", va="bottom",
                             fontsize=7)

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"Cenario {c}" for c in cenarios])
    axes[0].set_ylabel("Custo especifico (R$/kWh_ex)")
    axes[0].set_title("Custo exergetico por produto intermediario\n"
                      "(c_p,k de cada estagio)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3, axis="y")

    # (2) Share energetico de cada produto na carga
    width = 0.6
    bottom = np.zeros(len(cenarios))
    for label, col, cor in [
        ("FV direto", "share_FV_direto_pct", "#fbc02d"),
        ("BAT", "share_BAT_pct", "#7e57c2"),
        ("Diesel", "share_DSL_pct", "#6d4c41"),
    ]:
        valores = df[col].values
        axes[1].bar(x_pos, valores, width, bottom=bottom,
                    label=label, color=cor, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(valores):
            if v > 3:
                axes[1].text(x_pos[i], bottom[i] + v / 2,
                             f"{v:.0f}%", ha="center", va="center",
                             color="white", fontweight="bold", fontsize=9)
        bottom += valores

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"Cenario {c}" for c in cenarios])
    axes[1].set_ylabel("% da energia anual atendida")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Share energetico de cada produto\n(quanto cada um "
                      "atende da carga)", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle(f"Custo exergetico acumulado — configuracao {config} "
                 f"(otima dos 3 cenarios)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = Path(base_dir) / "outputs/figuras/fig_custo_exergetico_acumulado.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [c_p,k] OK -> {fig_path.name}")
        for _, row in df.iterrows():
            print(f"    Cen {row['cenario']}: "
                  f"FV={row['c_p_FV_direto']:.2f}  "
                  f"BAT={row['c_p_BAT']:.2f}  "
                  f"DSL={row['c_p_DSL']:.2f}  "
                  f"Carga={row['c_p_carga_global']:.2f}  R$/kWh_ex")

    return df


# ===========================================================================
# 3. TABELA TSATSARONIS COMPLETA (10 indicadores por componente)
# ===========================================================================
def gerar_tabela_tsatsaronis(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
    config: str = "OTIMO",
    verbose: bool = True,
) -> pd.DataFrame:
    """Gera a tabela exergoeconomica padrao Tsatsaronis (1993) com 10
    indicadores por componente (FV, BAT, Diesel) para a configuracao
    otima de cada cenario:

      Ex_F   exergia do combustivel/insumo do componente (kW)
      Ex_P   exergia do produto util (kW)
      Ex_D   exergia destruida (kW)
      y_D    taxa de destruicao = Ex_D / Ex_F_total
      eta_ex eficiencia exergetica = Ex_P / Ex_F
      c_F    custo unitario do insumo (R$/kWh_ex)
      c_P    custo unitario do produto (R$/kWh_ex)
      C_D    custo da destruicao = c_F * Ex_D (R$/h)
      f_k    fator exergoeconomico = CAPEX / (CAPEX + C_D + C_L)
      r_k    razao de melhoria = (c_P - c_F) / c_F

    Saidas: outputs/figuras/fig_tabela_tsatsaronis.png (3 sub-tabelas)
            outputs/tabelas/tabela_tsatsaronis.csv
    """
    if verbose:
        print("  [tsatsaronis] computando 10 indicadores x componente x cenario...")

    H = 8760.0  # horas/ano
    rows: List[Dict] = []

    # Custos unitarios "primarios" (c_F do insumo)
    # FV: insumo = sol (gratis -> c_F = 0)
    # Diesel: insumo = diesel S10 -> c_F = preco_diesel / (PCI * phi)
    # BAT: insumo = energia FV (c_F = c_p_FV)

    for cod_cen, por_cfg in analises.items():
        # Localiza a config desejada
        cfg_key = None
        for k in por_cfg.keys():
            if getattr(por_cfg[k], "codigo_config", "") == config:
                cfg_key = k; break
        if cfg_key is None:
            cfg_key = list(por_cfg.keys())[-1]
        a = por_cfg[cfg_key]
        r = resultados[cod_cen][cfg_key]

        # Energias anuais (kWh) -> potencias medias (kW)
        E_fv_total = r.energia_fv_util_kWh + r.energia_fv_curtail_kWh
        E_bat_in = r.energia_bat_carga_kWh
        E_bat_out = r.energia_bat_desc_kWh
        # E_dsl/E_carga acessados dentro de cada bloco por componente

        Ex_total_F = 0.0
        component_data = []

        # ---- FV ----
        fv = a.fontes.get("FV", None)
        if fv is not None and fv.exergia_util_kWh_ano > 0:
            P_fv_in_kW = E_fv_total / H * (1.0 / 0.18) if E_fv_total > 0 else 0  # sol incidente
            P_fv_out_kW = fv.exergia_util_kWh_ano / H
            Ex_D_fv = max(P_fv_in_kW - P_fv_out_kW, 0)
            eta_ex_fv = P_fv_out_kW / P_fv_in_kW if P_fv_in_kW > 0 else 0
            c_F_fv = 0.0  # sol e gratis
            c_P_fv = fv.custo_exergia_R_por_kWh
            C_D_fv = c_F_fv * Ex_D_fv  # zero, logo nao contribui
            CAPEX_anual = fv.capex_anualizado_R + fv.om_anual_R
            f_k_fv = a.fator_custo_por_componente.get("FV", 0)
            r_k_fv = float("inf") if c_F_fv == 0 else (c_P_fv - c_F_fv) / c_F_fv
            Ex_total_F += P_fv_in_kW
            component_data.append({
                "componente": "FV", "Ex_F_kW": P_fv_in_kW,
                "Ex_P_kW": P_fv_out_kW, "Ex_D_kW": Ex_D_fv,
                "eta_ex_pct": eta_ex_fv * 100,
                "c_F_R_kWh": c_F_fv, "c_P_R_kWh": c_P_fv,
                "C_D_R_h": C_D_fv,
                "CAPEX_R_h": CAPEX_anual / H,
                "f_k": f_k_fv,
                "r_k": np.nan if np.isinf(r_k_fv) else r_k_fv,
            })

        # ---- BAT ----
        bat = a.fontes.get("Bateria", None)
        if bat is not None and bat.exergia_util_kWh_ano > 0:
            P_bat_in_kW = E_bat_in / H
            P_bat_out_kW = E_bat_out / H
            Ex_D_bat = max(P_bat_in_kW - P_bat_out_kW, 0)  # round-trip losses
            eta_ex_bat = P_bat_out_kW / P_bat_in_kW if P_bat_in_kW > 0 else 0
            c_F_bat = component_data[0]["c_P_R_kWh"] if component_data else 0  # FV cost
            c_P_bat = bat.custo_exergia_R_por_kWh
            C_D_bat = c_F_bat * Ex_D_bat
            CAPEX_anual = bat.capex_anualizado_R + bat.om_anual_R
            f_k_bat = a.fator_custo_por_componente.get("Bateria", 0)
            r_k_bat = (c_P_bat - c_F_bat) / c_F_bat if c_F_bat > 0 else np.nan
            Ex_total_F += P_bat_in_kW
            component_data.append({
                "componente": "Bateria", "Ex_F_kW": P_bat_in_kW,
                "Ex_P_kW": P_bat_out_kW, "Ex_D_kW": Ex_D_bat,
                "eta_ex_pct": eta_ex_bat * 100,
                "c_F_R_kWh": c_F_bat, "c_P_R_kWh": c_P_bat,
                "C_D_R_h": C_D_bat,
                "CAPEX_R_h": CAPEX_anual / H,
                "f_k": f_k_bat,
                "r_k": r_k_bat,
            })

        # ---- DIESEL ----
        dsl = a.fontes.get("Diesel", None)
        if dsl is not None and dsl.exergia_util_kWh_ano > 0:
            P_dsl_out_kW = dsl.exergia_util_kWh_ano / H
            P_dsl_in_kW = P_dsl_out_kW / 0.36  # eficiencia eletrica diesel
            Ex_D_dsl = max(P_dsl_in_kW - P_dsl_out_kW, 0)
            eta_ex_dsl = P_dsl_out_kW / P_dsl_in_kW if P_dsl_in_kW > 0 else 0
            # c_F = custo do diesel por kWh exergetico do combustivel
            preco_diesel = 11.0  # baseline Rio Negro
            PCI = 10.03  # kWh/L
            phi = 1.065
            c_F_dsl = preco_diesel / (PCI * phi)
            c_P_dsl = dsl.custo_exergia_R_por_kWh
            C_D_dsl = c_F_dsl * Ex_D_dsl
            CAPEX_anual = dsl.capex_anualizado_R + dsl.om_anual_R
            f_k_dsl = a.fator_custo_por_componente.get("Diesel", 0)
            r_k_dsl = (c_P_dsl - c_F_dsl) / c_F_dsl if c_F_dsl > 0 else np.nan
            Ex_total_F += P_dsl_in_kW
            component_data.append({
                "componente": "Diesel", "Ex_F_kW": P_dsl_in_kW,
                "Ex_P_kW": P_dsl_out_kW, "Ex_D_kW": Ex_D_dsl,
                "eta_ex_pct": eta_ex_dsl * 100,
                "c_F_R_kWh": c_F_dsl, "c_P_R_kWh": c_P_dsl,
                "C_D_R_h": C_D_dsl,
                "CAPEX_R_h": CAPEX_anual / H,
                "f_k": f_k_dsl,
                "r_k": r_k_dsl,
            })

        # Computa y_D = Ex_D / Ex_F_total
        for d in component_data:
            d["y_D_pct"] = d["Ex_D_kW"] / Ex_total_F * 100 if Ex_total_F > 0 else 0
            d["cenario"] = cod_cen
            rows.append(d)

    df = pd.DataFrame(rows)
    out_dir = Path(base_dir) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "tabela_tsatsaronis.csv", index=False)

    # === Figura: 3 sub-tabelas (uma por cenario) ===
    cenarios_lst = sorted(df["cenario"].unique())
    fig, axes = plt.subplots(len(cenarios_lst), 1, figsize=(12, 8))
    if len(cenarios_lst) == 1:
        axes = [axes]

    for ax, cen in zip(axes, cenarios_lst):
        sub = df[df["cenario"] == cen].copy()
        ax.axis("off")
        ax.set_title(f"Cenario {cen} — Tabela exergoeconomica padrao "
                     f"(Tsatsaronis, 1993) — config {config}",
                     fontsize=11, fontweight="bold", loc="left")

        # Formata colunas para display
        def fmt(v, casas=2):
            if isinstance(v, float):
                if np.isnan(v): return "—"
                if abs(v) >= 100: return f"{v:.0f}"
                if abs(v) >= 10: return f"{v:.1f}"
                if abs(v) >= 1: return f"{v:.2f}"
                if abs(v) >= 0.01: return f"{v:.3f}"
                return f"{v:.2e}"
            return str(v)

        cols_ord = ["componente", "Ex_F_kW", "Ex_P_kW", "Ex_D_kW",
                    "y_D_pct", "eta_ex_pct", "c_F_R_kWh",
                    "c_P_R_kWh", "C_D_R_h", "f_k", "r_k"]
        sub_disp = sub[cols_ord].copy()
        for c in sub_disp.columns:
            if c != "componente":
                sub_disp[c] = sub_disp[c].apply(fmt)

        col_labels = ["Componente", "Ex_F\n(kW)", "Ex_P\n(kW)",
                      "Ex_D\n(kW)", "y_D\n(%)", "eta_ex\n(%)",
                      "c_F\n(R$/kWh)", "c_P\n(R$/kWh)",
                      "C_D\n(R$/h)", "f_k\n(-)", "r_k\n(-)"]

        tabela = ax.table(cellText=sub_disp.values,
                           colLabels=col_labels,
                           loc="center", cellLoc="center")
        tabela.auto_set_font_size(False)
        tabela.set_fontsize(8)
        tabela.scale(1, 1.6)
        for (rr, cc), cell in tabela.get_celld().items():
            if rr == 0:
                cell.set_text_props(weight="bold", color="white")
                cell.set_facecolor("#495057")
            else:
                cell.set_facecolor("#f8f9fa" if rr % 2 else "white")
            cell.set_edgecolor("#adb5bd")

    fig.suptitle("Tabelas Exergoeconomicas Padrao SPECO — "
                 "10 indicadores por componente",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = Path(base_dir) / "outputs/figuras/fig_tabela_tsatsaronis.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [tsatsaronis] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 4. PROJECAO c_ex(t) ao longo de 15 anos
# ===========================================================================
def gerar_projecao_cex_horizonte(
    projecoes: Dict[str, Dict[str, pd.DataFrame]],
    base_dir: str,
    config: str = "OTIMO",
    verbose: bool = True,
) -> pd.DataFrame:
    """Plota a evolucao do c_ex anualizado para a configuracao otima
    em cada um dos 3 cenarios, ao longo de 15 anos. Mostra:
      - degradacao FV (0,5%/ano -> menos exergia produzida)
      - troca de bateria no ano 12 (CAPEX extra -> c_ex sobe)
      - inflacao real do diesel (se aplicavel)

    Saida: outputs/figuras/fig_projecao_cex_15anos.png
           outputs/tabelas/projecao_cex.csv
    """
    if verbose:
        print(f"  [projecao-cex] gerando curva c_ex(t) para {config}...")

    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}
    fig, ax = plt.subplots(figsize=(11, 6))
    rows = []

    for cod_cen, por_cfg in projecoes.items():
        # Localiza config
        cfg_key = None
        for k in por_cfg.keys():
            # Procura a config otima: novo marcador "OTIMO" (ou legacy "C15"
            # para retrocompatibilidade com analises geradas antes da
            # renumeracao C1..C30).
            if (k.startswith("OTIMO") or "BAT_EOL" in k
                    or k.endswith("OTIMO")
                    or k.startswith("C15") or k.endswith("C15")):
                cfg_key = k; break
        if cfg_key is None:
            cfg_key = list(por_cfg.keys())[-1]
        df_proj = por_cfg[cfg_key]

        # Calcula c_ex = custo_op_R / energia_total_atendida
        # E_total = E_fv + E_eol + E_bat + E_diesel (energia entregue a carga)
        if all(c in df_proj.columns for c in
               ["custo_op_R", "E_fv_kWh", "E_eol_kWh", "E_bat_kWh", "E_diesel_kWh"]):
            E_total = (df_proj["E_fv_kWh"] + df_proj["E_eol_kWh"]
                       + df_proj["E_bat_kWh"] + df_proj["E_diesel_kWh"])
            c_ex_t = (df_proj["custo_op_R"] / E_total.replace(0, np.nan)).values
        elif "LCOE_R_por_kWh" in df_proj.columns:
            # fallback: usa LCOE como proxy (sistema eletrico: c_ex ~= LCOE)
            c_ex_t = df_proj["LCOE_R_por_kWh"].values
        else:
            if verbose:
                print(f"    Cen {cod_cen}: nao achei colunas para c_ex, pulando")
            continue

        anos = df_proj["ano"].values if "ano" in df_proj.columns else np.arange(1, len(c_ex_t) + 1)
        cor = cores_cen.get(cod_cen, "#888888")
        ax.plot(anos, c_ex_t, "o-", color=cor, lw=2, markersize=5,
                label=f"Cenario {cod_cen}")
        # Marca troca de bateria
        if 12 in anos:
            idx_12 = list(anos).index(12)
            ax.scatter([12], [c_ex_t[idx_12]], s=200, color=cor,
                       marker="*", edgecolor="black", linewidth=1, zorder=5)

        for ano, val in zip(anos, c_ex_t):
            rows.append({"cenario": cod_cen, "ano": int(ano),
                         "c_ex_R_kWh": float(val)})

    ax.axvline(12, color="#e91e63", ls="--", alpha=0.4,
               label="ano 12 = troca BAT (estrelas)")
    ax.set_xlabel("Ano do horizonte de projecao")
    ax.set_ylabel("c_ex (R$/kWh_ex)")
    ax.set_title("Projecao do c_ex ao longo de 15 anos\n"
                 "(efeitos: degradacao FV 0,5%/ano + troca BAT ano 12 + "
                 "inflacao diesel)",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = Path(base_dir) / "outputs/figuras/fig_projecao_cex_15anos.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(Path(base_dir) / "outputs/tabelas/projecao_cex.csv", index=False)
    if verbose:
        print(f"  [projecao-cex] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 5. PARETO c_ex x CO2
# ===========================================================================
def gerar_pareto_cex_co2(
    base_dir: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Le tabela_exergoeconomica_comparativa.csv e plota Pareto
    (CO2_ton_ano, c_ex_global). Identifica configuracoes nao-dominadas.

    Saida: outputs/figuras/fig_pareto_cex_co2.png
    """
    if verbose:
        print("  [pareto-co2] gerando Pareto c_ex x CO2...")

    # Pega CO2 do resumo_global, c_ex e familia da tabela exergoeconomica
    csv_resumo = Path(base_dir) / "outputs/tabelas/resumo_global.csv"
    csv_exer = Path(base_dir) / "outputs/tabelas/tabela_exergoeconomica_comparativa.csv"
    if not csv_resumo.exists() or not csv_exer.exists():
        print("    AVISO: CSVs necessarios nao existem - pulando")
        return pd.DataFrame()

    df_r = pd.read_csv(csv_resumo)
    df_e = pd.read_csv(csv_exer)

    # Merge por cenario + codigo_config
    df = df_r.merge(
        df_e[["cenario", "codigo_config", "familia", "rank_exergoeconomico"]],
        on=["cenario", "codigo_config"], how="inner",
        suffixes=("", "_dup"))
    co2_col = "CO2_ton_ano"
    if co2_col not in df.columns:
        if verbose:
            print(f"    AVISO: coluna {co2_col} ausente — pulando")
        return df

    fig, ax = plt.subplots(figsize=(11, 6))
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}
    markers_fam = {1: "o", 2: "s", 3: "^", 4: "D", 5: "*"}

    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[df["cenario"] == cod_cen]
        for _, row in sub.iterrows():
            fam = int(row.get("familia", 1))
            ax.scatter(row[co2_col], row["c_ex_global_R_kWh"],
                       s=80, color=cores_cen.get(cod_cen, "#888888"),
                       marker=markers_fam.get(fam, "o"),
                       edgecolor="black", linewidth=0.6, alpha=0.85,
                       label=f"Cenario {cod_cen}" if fam == 1 else "")
            # anota codigo da config
            ax.annotate(row["codigo_config"], (row[co2_col], row["c_ex_global_R_kWh"]),
                        xytext=(4, 4), textcoords="offset points",
                        fontsize=6, alpha=0.6)

    # Computa fronteira de Pareto (c_ex e CO2 ambos a minimizar)
    for cod_cen in sorted(df["cenario"].unique()):
        sub = df[df["cenario"] == cod_cen].sort_values(co2_col)
        pareto_x, pareto_y = [], []
        c_ex_min = float("inf")
        for _, row in sub.iterrows():
            if row["c_ex_global_R_kWh"] < c_ex_min:
                c_ex_min = row["c_ex_global_R_kWh"]
                pareto_x.append(row[co2_col])
                pareto_y.append(row["c_ex_global_R_kWh"])
        ax.plot(pareto_x, pareto_y, "--", color=cores_cen.get(cod_cen, "#888888"),
                lw=1.5, alpha=0.5)

    ax.set_xlabel(f"Emissoes de CO2 ({co2_col})")
    ax.set_ylabel("c_ex global (R$/kWh_ex)")
    ax.set_title("Pareto c_ex x CO2: trade-off custo exergetico x impacto ambiental\n"
                 "fronteira tracejada = configuracoes nao-dominadas (otimas em ambos)",
                 fontsize=11, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = Path(base_dir) / "outputs/figuras/fig_pareto_cex_co2.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [pareto-co2] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 6. PERFIL 24h SAZONAL (4 paineis: 4 estacoes)
# ===========================================================================
def gerar_perfil_24h_sazonal(
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    cenarios_obj: Dict,
    base_dir: str,
    config: str = "OTIMO",
    cenario_alvo: str = "A",
    verbose: bool = True,
) -> None:
    """Para a config otima do cenario_alvo, extrai 4 dias representativos
    (jan, abr, jul, out) e plota perfil 24h de demanda + FV + bateria + diesel.

    Saida: outputs/figuras/fig_perfil_24h_sazonal.png
    """
    if verbose:
        print(f"  [perfil-24h] gerando perfil sazonal para {cenario_alvo}/{config}...")

    # Localiza config
    por_cfg = resultados.get(cenario_alvo, {})
    cfg_key = None
    for k in por_cfg.keys():
        a_codigo = getattr(por_cfg[k], "codigo_config", "")
        if a_codigo == config:
            cfg_key = k; break
    if cfg_key is None:
        cfg_key = list(por_cfg.keys())[-1]
    r = por_cfg.get(cfg_key)
    if r is None or r.df is None:
        if verbose:
            print("    AVISO: nao achei DataFrame de despacho — pulando")
        return

    df = r.df
    # Dias representativos: jan-15, abr-15, jul-15, out-15
    dias = [(15, "Verao (15-jan)"),
            (105, "Outono (15-abr)"),
            (196, "Inverno (15-jul)"),
            (288, "Primavera (15-out)")]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    axes = axes.flatten()

    for ax, (dia, label) in zip(axes, dias):
        h0 = (dia - 1) * 24
        h1 = h0 + 24
        sub = df.iloc[h0:h1] if len(df) >= h1 else df.iloc[:24]
        horas = np.arange(24)

        ax.fill_between(horas, 0, sub["P_fv_kW"], color="#fbc02d",
                        alpha=0.7, label="FV (direto+BAT)", step="mid")
        # bateria descarga aparece como negativo se quisermos, mas eu prefiro positivo
        ax.fill_between(horas, sub["P_fv_kW"], sub["P_fv_kW"] + sub["P_bat_desc_kW"],
                        color="#7e57c2", alpha=0.7, label="BAT descarga", step="mid")
        ax.fill_between(horas,
                        sub["P_fv_kW"] + sub["P_bat_desc_kW"],
                        sub["P_fv_kW"] + sub["P_bat_desc_kW"] + sub["P_dsl_kW"]
                        if "P_dsl_kW" in sub.columns else sub["P_fv_kW"] + sub["P_bat_desc_kW"],
                        color="#6d4c41", alpha=0.6, label="Diesel", step="mid")
        ax.plot(horas, sub["carga_kW"], "k-", lw=2, label="Demanda")

        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Hora do dia")
        ax.set_ylabel("Potencia (kW)")
        ax.set_xlim(0, 23)
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle(f"Perfil sazonal 24h — Cenario {cenario_alvo}, config {cfg_key}\n"
                 "(operacao tipica em 4 dias representativos)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = Path(base_dir) / f"outputs/figuras/fig_perfil_24h_sazonal_{cenario_alvo}.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  [perfil-24h] OK -> {fig_path.name}")


# ===========================================================================
# 7. CO2 EVITADO + CUSTO SOCIAL DO CARBONO
# ===========================================================================
def gerar_co2_e_custo_social(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
    preco_carbono_R_ton: float = 200.0,
    config: str = "OTIMO",
    verbose: bool = True,
) -> pd.DataFrame:
    """Para cada cenario, computa:
      - CO2 emitido pelo baseline (C1, so diesel) [ton/ano]
      - CO2 emitido pelo otimo (C15) [ton/ano]
      - CO2 EVITADO [ton/ano]
      - Custo social do carbono evitado [R$/ano] = CO2_evitado * preco_carbono

    Saidas:
      outputs/figuras/fig_co2_custo_social.png  (2 paineis: ton/ano + R$/ano)
      outputs/tabelas/co2_custo_social.csv
    """
    if verbose:
        print(f"  [co2-social] computando CO2 evitado e custo social "
              f"(preco={preco_carbono_R_ton:.0f} R$/ton)...")

    rows = []
    for cod_cen, por_cfg in analises.items():
        # Baseline = C1 (so diesel)
        c1_key = next((k for k in por_cfg.keys()
                       if getattr(por_cfg[k], "codigo_config", "") == "C1"), None)
        c15_key = next((k for k in por_cfg.keys()
                        if getattr(por_cfg[k], "codigo_config", "") == config), None)
        if c1_key is None or c15_key is None:
            continue

        co2_baseline = por_cfg[c1_key].co2_emitido_ton_ano
        co2_otimo = por_cfg[c15_key].co2_emitido_ton_ano
        co2_evitado = co2_baseline - co2_otimo
        custo_social_evitado = co2_evitado * preco_carbono_R_ton  # R$/ano

        rows.append({
            "cenario": cod_cen,
            "co2_baseline_ton_ano": co2_baseline,
            "co2_otimo_ton_ano": co2_otimo,
            "co2_evitado_ton_ano": co2_evitado,
            "custo_social_evitado_R_ano": custo_social_evitado,
            "custo_social_evitado_15a_R": custo_social_evitado * 15,
        })
        if verbose:
            print(f"    Cen {cod_cen}: evita {co2_evitado:.1f} ton CO2/ano "
                  f"-> R${custo_social_evitado:,.0f}/ano "
                  f"(R${custo_social_evitado*15/1000:,.0f} k em 15 anos)")

    df = pd.DataFrame(rows)
    df.to_csv(Path(base_dir) / "outputs/tabelas/co2_custo_social.csv", index=False)

    # === Figura ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cores_cen = ["#1f4e79", "#c04848", "#2e7d32"]
    cenarios_lst = df["cenario"].tolist()
    x_pos = np.arange(len(cenarios_lst))

    # (1) CO2 (baseline x otimo x evitado)
    width = 0.25
    axes[0].bar(x_pos - width, df["co2_baseline_ton_ano"], width,
                label="Diesel puro (C1)", color="#6d4c41",
                edgecolor="black", linewidth=0.5)
    axes[0].bar(x_pos, df["co2_otimo_ton_ano"], width,
                label=f"Otimo ({config})", color="#2e7d32",
                edgecolor="black", linewidth=0.5)
    axes[0].bar(x_pos + width, df["co2_evitado_ton_ano"], width,
                label="Evitado", color="#fbc02d",
                edgecolor="black", linewidth=0.5)
    for i, v in enumerate(df["co2_evitado_ton_ano"]):
        axes[0].text(x_pos[i] + width, v + 0.1, f"{v:.1f}", ha="center",
                     va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"Cen. {c}" for c in cenarios_lst])
    axes[0].set_ylabel("Emissoes de CO2 (ton/ano)")
    axes[0].set_title("CO2 emitido vs evitado (baseline = C1)",
                      fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    # (2) Custo social do carbono
    axes[1].bar(x_pos, df["custo_social_evitado_R_ano"] / 1000, width=0.5,
                color=cores_cen[:len(cenarios_lst)],
                edgecolor="black", linewidth=0.5)
    for i, v in enumerate(df["custo_social_evitado_R_ano"]):
        axes[1].text(x_pos[i], v / 1000 + 0.05, f"R$ {v/1000:.1f}k/ano",
                     ha="center", va="bottom", fontsize=9,
                     fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"Cen. {c}" for c in cenarios_lst])
    axes[1].set_ylabel("Beneficio social (R$ mil / ano)")
    axes[1].set_title(f"Custo social de carbono evitado\n"
                      f"(preco = {preco_carbono_R_ton:.0f} R$/ton CO2)",
                      fontweight="bold")
    axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle("Indicadores ambientais rigorosos — CO2 (estequiometrico) "
                 "+ custo social do carbono\n"
                 "Apenas indicadores quantitativamente confiaveis: CO2 vem "
                 "de balanco atomico (~1% erro)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = Path(base_dir) / "outputs/figuras/fig_co2_custo_social.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  [co2-social] OK -> {fig_path.name}")
    return df


# ===========================================================================
# 8. RISCO x RETORNO (VPL_medio x sigma do Monte Carlo)
# ===========================================================================
def gerar_risco_retorno(
    base_dir: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Le os CSVs do Monte Carlo (outputs/monte_carlo/) e gera scatter
    (sigma vs media) por configuracao/cenario. Configuracoes "boas" sao
    canto superior esquerdo: alto VPL/baixo c_ex, baixa variancia.

    Saida: outputs/figuras/fig_risco_retorno.png
    """
    if verbose:
        print("  [risco-retorno] gerando scatter risco x retorno...")

    mc_dir = Path(base_dir) / "outputs/monte_carlo"
    if not mc_dir.exists():
        if verbose:
            print(f"    AVISO: {mc_dir} nao existe — rode Monte Carlo primeiro")
        return pd.DataFrame()

    # Procura CSV com amostras
    csvs = list(mc_dir.glob("*.csv"))
    samples_csv = next((c for c in csvs if "amostras" in c.name.lower()
                        or "samples" in c.name.lower()), None)
    if samples_csv is None:
        # Tenta achar qualquer csv com c_ex e cenario
        for c in csvs:
            try:
                df_test = pd.read_csv(c, nrows=1)
                if "c_ex" in str(df_test.columns).lower() and "cenario" in str(df_test.columns).lower():
                    samples_csv = c; break
            except Exception:
                continue
    if samples_csv is None:
        if verbose:
            print("    AVISO: nao achei CSV de amostras MC - pulando")
        return pd.DataFrame()

    if verbose:
        print(f"    usando {samples_csv.name}")
    df = pd.read_csv(samples_csv)
    # Detecta coluna c_ex e cenario
    col_c_ex = next((c for c in df.columns if c.lower().startswith("c_ex")
                      or c.lower() == "cex"), None)
    col_cen = next((c for c in df.columns if c.lower() in ("cenario", "scenario")), None)
    if col_c_ex is None or col_cen is None:
        if verbose:
            print(f"    AVISO: colunas disponiveis: {list(df.columns)}")
        return pd.DataFrame()

    # Agrupa por cenario
    stats = df.groupby(col_cen)[col_c_ex].agg(["mean", "std"]).reset_index()
    stats.columns = ["cenario", "media_c_ex", "sigma_c_ex"]
    stats.to_csv(Path(base_dir) / "outputs/tabelas/risco_retorno.csv", index=False)

    # === Figura: scatter ===
    fig, ax = plt.subplots(figsize=(10, 6))
    cores_cen = {"A": "#1f4e79", "B": "#c04848", "C": "#2e7d32"}

    for _, row in stats.iterrows():
        cor = cores_cen.get(row["cenario"], "#888888")
        ax.scatter(row["sigma_c_ex"], row["media_c_ex"],
                   s=300, color=cor, alpha=0.85, edgecolor="black",
                   linewidth=1.5,
                   label=f"Cenario {row['cenario']}")
        ax.annotate(f"  Cen. {row['cenario']}\n  c_ex={row['media_c_ex']:.3f}\n  σ={row['sigma_c_ex']:.3f}",
                    (row["sigma_c_ex"], row["media_c_ex"]),
                    xytext=(8, 0), textcoords="offset points",
                    fontsize=9, va="center")

    ax.set_xlabel("Risco — desvio padrao do c_ex (R$/kWh_ex)")
    ax.set_ylabel("Custo medio — c_ex (R$/kWh_ex)\n"
                  "(menor = melhor)")
    ax.invert_yaxis()  # menor = melhor, no topo
    ax.set_title("Risco x Retorno (Monte Carlo)\n"
                 "ideal = canto superior esquerdo (baixo custo + baixa "
                 "variancia)",
                 fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    fig_path = Path(base_dir) / "outputs/figuras/fig_risco_retorno.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  [risco-retorno] OK -> {fig_path.name}")
    return stats


# ===========================================================================
# 9. SHARES PERCENTUAIS EMPILHADOS (visualizacao da Tabela 2.4)
# ===========================================================================
def gerar_shares_percentuais_stacked(
    base_dir: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Le percentuais_todas_configs.csv e gera uma figura com 3 paineis
    (1 por cenario), cada um mostrando barras empilhadas com a
    composicao percentual de cada configuracao C1-C15:
       FV (%) + Eolica (%) + Diesel (%) = 100% (atendido)
       + Deficit (%) (eventual nao-atendido)

    A eolica eh sempre incluida (mesmo que 0%) para evidenciar onde
    foi tentada e onde foi excluida.

    Saida: outputs/figuras/fig_shares_percentuais.png
    """
    if verbose:
        print("  [shares-stacked] gerando figura de shares percentuais...")

    csv_path = Path(base_dir) / "outputs/tabelas/percentuais_todas_configs.csv"
    if not csv_path.exists():
        if verbose:
            print(f"    AVISO: {csv_path} nao existe — pulando")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)

    cenarios_lst = sorted(df["cenario"].unique())
    fig, axes = plt.subplots(len(cenarios_lst), 1,
                              figsize=(13, 4 * len(cenarios_lst)))
    if len(cenarios_lst) == 1:
        axes = [axes]

    # Cores por fonte
    cor_fv = "#fbc02d"     # amarelo
    cor_eol = "#26c6da"    # ciano
    cor_dsl = "#6d4c41"    # marrom
    cor_def = "#e57373"    # vermelho claro (deficit)

    for ax, cen in zip(axes, cenarios_lst):
        sub = df[df["cenario"] == cen].sort_values("codigo_config",
            key=lambda s: s.str.extract(r"(\d+)").astype(int)[0])

        n = len(sub)
        x = np.arange(n)
        labels = sub["codigo_config"].tolist()

        s_fv = sub["share_FV_%"].values
        s_eol = sub["share_EOL_%"].values
        s_dsl = sub["share_Diesel_%"].values
        atendido = s_fv + s_eol + s_dsl
        s_def = 100.0 - atendido  # deficit eventual

        # Empilha
        ax.bar(x, s_fv, color=cor_fv, edgecolor="white", linewidth=0.5,
               label="FV", width=0.7)
        ax.bar(x, s_eol, bottom=s_fv, color=cor_eol, edgecolor="white",
               linewidth=0.5, label="Eolica", width=0.7)
        ax.bar(x, s_dsl, bottom=s_fv + s_eol, color=cor_dsl,
               edgecolor="white", linewidth=0.5, label="Diesel", width=0.7)
        ax.bar(x, s_def, bottom=s_fv + s_eol + s_dsl, color=cor_def,
               edgecolor="white", linewidth=0.5, label="Deficit", width=0.7,
               alpha=0.8)

        # Anotacoes nas barras com numero (so se > 5%)
        for i in range(n):
            cumul = 0.0
            for valor, cor_fonte in [(s_fv[i], "black"),
                                       (s_eol[i], "black"),
                                       (s_dsl[i], "white"),
                                       (s_def[i], "black")]:
                if valor > 5:
                    ax.text(x[i], cumul + valor / 2, f"{valor:.0f}%",
                            ha="center", va="center", fontsize=7,
                            color=cor_fonte, fontweight="bold")
                cumul += valor

        # Linha de 100%
        ax.axhline(100, color="black", lw=0.5, ls=":", alpha=0.4)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("% da demanda anual")
        ax.set_title(f"Cenario {cen} — Composicao percentual de cada "
                     f"configuracao (C1 a C15)",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9, ncol=4,
                  bbox_to_anchor=(1, 1.10))
        ax.grid(alpha=0.3, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Shares percentuais por configuracao — visualizacao "
                 "graf. da Tabela 2.4\n"
                 "(eolica incluida mesmo se zerada — mostra onde foi "
                 "tentada e onde foi excluida no modo Rio Negro)",
                 fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig_path = Path(base_dir) / "outputs/figuras/fig_shares_percentuais.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  [shares-stacked] OK -> {fig_path.name}")
    return df


# ===========================================================================
# Wrapper
# ===========================================================================
def rodar_extensoes_exergoeconomia(
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]],
    resultados: Dict[str, Dict[str, ResultadoDespacho]],
    base_dir: str,
    config: str = "OTIMO",
    projecoes: Optional[Dict[str, Dict[str, pd.DataFrame]]] = None,
    cenarios_obj: Optional[Dict] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Roda todas as extensoes da exergoeconomia (8 analises).

    Os argumentos opcionais (projecoes, cenarios_obj) sao usados pelas
    novas analises (projecao_cex, perfil_24h). Se omitidos, essas
    analises sao puladas com aviso.
    """
    if verbose:
        print("\n" + "=" * 70)
        print("EXTENSOES DA EXERGOECONOMIA — Sankey + c_p,k + Tsatsaronis "
              "+ projecao + Pareto + 24h + CO2 + Risco")
        print("=" * 70)

    out = {}
    out["sankey_paths"] = gerar_sankey_exergia(analises, resultados, base_dir,
                                                config=config, verbose=verbose)
    out["custo_acumulado"] = gerar_custo_exergetico_acumulado(
        analises, resultados, base_dir, config=config, verbose=verbose)
    out["tsatsaronis"] = gerar_tabela_tsatsaronis(
        analises, resultados, base_dir, config=config, verbose=verbose)

    if projecoes is not None:
        out["projecao_cex"] = gerar_projecao_cex_horizonte(
            projecoes, base_dir, config=config, verbose=verbose)
    elif verbose:
        print("  [projecao-cex] pulado (projecoes nao fornecido)")

    out["pareto_co2"] = gerar_pareto_cex_co2(base_dir, verbose=verbose)

    if cenarios_obj is not None and resultados is not None:
        for cen in resultados.keys():
            gerar_perfil_24h_sazonal(resultados, cenarios_obj, base_dir,
                                      config=config, cenario_alvo=cen,
                                      verbose=verbose)
    elif verbose:
        print("  [perfil-24h] pulado (cenarios_obj nao fornecido)")

    out["co2_social"] = gerar_co2_e_custo_social(
        analises, resultados, base_dir, config=config, verbose=verbose)

    out["risco_retorno"] = gerar_risco_retorno(base_dir, verbose=verbose)

    out["shares_stacked"] = gerar_shares_percentuais_stacked(
        base_dir, verbose=verbose)

    if verbose:
        print("=" * 70)
        print("Extensoes da exergoeconomia concluidas (9 analises).")
        print("=" * 70)
    return out
