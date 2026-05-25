"""
exportar_tabelas_excel.py — Consolida todas as tabelas CSV em um unico
arquivo XLSX com cada CSV como uma aba (sheet) separada.

Resolve o problema do Excel pt-BR nao reconhecer corretamente CSVs com
separador ',' e ponto decimal '.': abrindo o XLSX gerado, todas as
tabelas aparecem corretamente, sem precisar configurar separadores.

Uso:
    python src/exportar_tabelas_excel.py

Saida:
    outputs/tabelas/_TODAS_AS_TABELAS.xlsx
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "outputs" / "tabelas"
SUBDIRS_EXTRA = [
    ROOT / "outputs" / "grid",
    ROOT / "outputs" / "grid_refinado",
    ROOT / "outputs" / "cross_validate",
    ROOT / "outputs" / "monte_carlo",
    ROOT / "outputs" / "monte_carlo_estendido",
    ROOT / "outputs" / "monte_carlo_reotim",
    ROOT / "outputs" / "sobol",
]
XLSX_PATH = TAB_DIR / "_TODAS_AS_TABELAS.xlsx"


# Ordem logica das tabelas (capitulos da metodologia)
ORDEM_PREFERIDA = [
    # Cap. 1 — Motor 0D
    "motor_0d_validacao",
    "motor_curva_carga",
    "motor_balanco_exergetico",
    "motor_sensibilidade",
    # Cap. 2 — Exergoeconomia
    "tabela_exergoeconomica_comparativa",
    "resumo_global",
    "exergoeconomia_A",
    "exergoeconomia_B",
    "exergoeconomia_C",
    "percentuais_todas_configs",
    "tabela_tsatsaronis",
    "custo_exergetico_acumulado",
    "projecao_cex",
    "co2_custo_social",
    "risco_retorno",
    # Projecoes individuais (vem todas)
    # Cap. 3 — Otimizacao LP
    "tabela_otimizacao",
    "tabela_sensibilidade_horizonte",
    "tabela_stress",
    "tabela_stress_c4_vs_c5",
    "precos_duais",
    "restricoes_ativas",
    "restricoes_ativas_detalhada",
    "sensibilidade_parametrica_lp",
    "breakeven_pontos",
    "sweep_share_renovavel",
    "invariancia_ordem",
    "analise_escala",
    "sensibilidade_2d",
    "orcamento_limitado",
]


def _truncar_nome_aba(nome: str, usados: set) -> str:
    """Trunca o nome para max 31 chars (limite Excel) e garante unico."""
    base = nome[:31]
    if base not in usados:
        usados.add(base)
        return base
    # Adiciona sufixo numerico se ja existe
    for i in range(2, 100):
        sufixo = f"_{i}"
        candidato = base[:31 - len(sufixo)] + sufixo
        if candidato not in usados:
            usados.add(candidato)
            return candidato
    return base  # fallback


def _formatar_aba(writer, nome_aba: str, df: pd.DataFrame) -> None:
    """Aplica formatacao basica: negrito + freeze panes + auto-fit."""
    ws = writer.sheets[nome_aba]
    # Freeze primeira linha (cabecalho)
    ws.freeze_panes = "A2"
    # Negrito no cabecalho
    from openpyxl.styles import Font, PatternFill, Alignment
    bold = Font(bold=True, color="FFFFFF")
    fill = PatternFill("solid", fgColor="495057")
    center = Alignment(horizontal="center", vertical="center")
    for cell in ws[1]:
        cell.font = bold
        cell.fill = fill
        cell.alignment = center
    # Auto-fit columns (limite 50 chars)
    for col_idx, col_name in enumerate(df.columns, 1):
        max_len = max(
            len(str(col_name)),
            df[col_name].astype(str).str.len().max() if len(df) > 0 else 0,
        )
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = \
            min(max_len + 2, 50)


def exportar_todas_tabelas(verbose: bool = True) -> str:
    """Le todos os CSVs de outputs/tabelas/ + subpastas e gera 1 XLSX
    consolidado."""
    if verbose:
        print(f"[xlsx] consolidando CSVs em {XLSX_PATH.name}...")

    # Coleta todos os CSVs
    csvs: Dict[str, Path] = {}
    if TAB_DIR.exists():
        for p in TAB_DIR.glob("*.csv"):
            csvs[p.stem] = p
    for sub in SUBDIRS_EXTRA:
        if sub.exists():
            for p in sub.glob("*.csv"):
                # Prefixa com o nome do subdir (ex: "sobol_indices")
                nome = f"{sub.name}_{p.stem}" if p.stem not in csvs else f"{sub.name}_{p.stem}"
                csvs[nome] = p

    if not csvs:
        if verbose:
            print(f"  [xlsx] nenhum CSV encontrado em {TAB_DIR}")
        return ""

    # Ordena: primeiro os da lista preferida (na ordem), depois alfabetico
    ordem = []
    for nome in ORDEM_PREFERIDA:
        if nome in csvs:
            ordem.append(nome)
    for nome in sorted(csvs.keys()):
        if nome not in ordem:
            ordem.append(nome)

    if verbose:
        print(f"  [xlsx] {len(ordem)} tabelas a exportar")

    # Cria sumario na primeira aba
    sumario_rows = []
    XLSX_PATH.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        # Aba SUMARIO sera escrita por ultimo
        usados = {"SUMARIO"}

        for nome in ordem:
            try:
                df = pd.read_csv(csvs[nome])
            except Exception as exc:
                if verbose:
                    print(f"    [aviso] falha ao ler {nome}: {exc}")
                continue

            nome_aba = _truncar_nome_aba(nome, usados)
            df.to_excel(writer, sheet_name=nome_aba, index=False)
            _formatar_aba(writer, nome_aba, df)
            sumario_rows.append({
                "Aba": nome_aba,
                "Arquivo CSV": csvs[nome].name,
                "Linhas": len(df),
                "Colunas": len(df.columns),
                "Categoria": _categorizar(nome),
            })
            if verbose:
                print(f"    OK {nome_aba} ({len(df)} linhas, {len(df.columns)} cols)")

        # Aba SUMARIO no inicio
        df_sumario = pd.DataFrame(sumario_rows)
        df_sumario.to_excel(writer, sheet_name="SUMARIO", index=False)
        _formatar_aba(writer, "SUMARIO", df_sumario)

        # Reordena para SUMARIO ficar primeiro
        wb = writer.book
        wb.move_sheet("SUMARIO", offset=-len(wb.sheetnames) + 1)

    tam_kb = XLSX_PATH.stat().st_size / 1024
    if verbose:
        print(f"[xlsx] OK -> {XLSX_PATH} ({tam_kb:.0f} KB, "
              f"{len(sumario_rows)} abas + SUMARIO)")
    return str(XLSX_PATH)


def _categorizar(nome: str) -> str:
    """Categoriza a tabela por capitulo da metodologia."""
    if nome.startswith("motor_"):
        return "Cap. 1 — Motor 0D"
    if any(s in nome for s in ["exergo", "tsatsaronis", "custo_exer",
                                 "projecao_cex", "co2_", "risco_",
                                 "percentuais", "resumo_global"]):
        return "Cap. 2 — Exergoeconomia"
    if any(s in nome for s in ["projecao_"]):
        return "Cap. 2 — Projecoes"
    if any(s in nome for s in ["tabela_otim", "tabela_sens", "tabela_stress",
                                 "precos_duais", "restricoes", "sensibilidade",
                                 "breakeven", "sweep_share", "invariancia",
                                 "analise_escala", "orcamento"]):
        return "Cap. 3 — Otimizacao LP"
    if nome.startswith("sobol"):
        return "Cap. 3A — Sobol"
    if nome.startswith("monte_carlo"):
        return "Cap. 3A — Monte Carlo"
    if nome.startswith("grid"):
        return "Cap. 3A — Grid"
    if nome.startswith("cross"):
        return "Cap. 3A — Cross-validate"
    return "Outros"


if __name__ == "__main__":
    exportar_todas_tabelas()
