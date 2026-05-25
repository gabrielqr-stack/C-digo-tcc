"""
exportar_relatorio_xlsx.py — Excel profissional multi-aba do TCC.

Gera arquivo .xlsx com formatacao (moeda R$, cores por categoria, alinhamento,
largura de coluna automatica) inspirado no relatorio executivo padrao.

Diferente de exportar_tabelas_excel.py (que consolida CSVs existentes),
este gera um relatorio NOVO a partir dos objetos in-memory (resultado da
pipeline) e adiciona formatacao profissional.

Abas geradas:
  1. Capa            - Identificacao, data, sumario executivo
  2. Dimensionamento - Capacidades otimas por metodo (continuo/discreto/estocastico)
  3. Financeiro      - VPL, TIR, IBC, Payback, Status por cenario
  4. Origem_Energia  - Sankey-friendly: cada kWh origem -> destino
  5. Origem_Perdas   - Camada 4: perdas eletricas por caminho
  6. Premissas_Perdas- Fatores de perda e documentacao
  7. Hipoteses       - Premissas gerais do estudo

Cores das abas (inspirado em template profissional):
  Capa: cinza escuro
  Dimensionamento: azul
  Financeiro: verde escuro
  Origem_Energia: laranja
  Origem_Perdas: roxo (7030A0)
  Premissas: cinza claro
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


# Paleta de cores (hex sem #) para abas
COR_ABA = {
    "Capa":             "595959",  # cinza escuro
    "Dimensionamento":  "4472C4",  # azul
    "Financeiro":       "548235",  # verde escuro
    "Origem_Energia":   "ED7D31",  # laranja
    "Origem_Perdas":    "7030A0",  # roxo
    "Premissas_Perdas": "808080",  # cinza
    "Hipoteses":        "BFBFBF",  # cinza claro
}


def _is_money_column(header: str) -> bool:
    """Heuristica: coluna contem moeda?"""
    h = header.lower()
    return any(k in h for k in [
        "capex_r", "vpl_r", "custo_r", "preco_r", "fluxo_r",
        "economia_r", "receita_r", "r_ano", "_r$", "_r_",
        "ibc",  # IBC eh adimensional mas formata como numero
    ])


def _is_pct_column(header: str) -> bool:
    h = header.lower()
    return any(k in h for k in [
        "_pct", "fracao_", "frac_", "renov_", "tir_aa", "_share",
    ])


def _aplicar_formato_currency(ws, money_cols: list) -> None:
    """Aplica formato moeda BR R$ #,##0.00 nas colunas listadas."""
    try:
        from openpyxl.utils import get_column_letter
    except ImportError:
        return
    for col_idx in money_cols:
        letter = get_column_letter(col_idx)
        for row in ws[f"{letter}2:{letter}{ws.max_row}"]:
            for cell in row:
                cell.number_format = 'R$ #,##0.00'


def _aplicar_formato_pct(ws, pct_cols: list) -> None:
    try:
        from openpyxl.utils import get_column_letter
    except ImportError:
        return
    for col_idx in pct_cols:
        letter = get_column_letter(col_idx)
        for row in ws[f"{letter}2:{letter}{ws.max_row}"]:
            for cell in row:
                cell.number_format = '0.00%'


def _aplicar_estilo_aba(ws, cor_hex: str) -> None:
    """Configura cor da aba, congelar painel, header em negrito."""
    try:
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return
    # Cor da aba (lateral)
    ws.sheet_properties.tabColor = cor_hex
    # Congela primeira linha
    ws.freeze_panes = "A2"
    # Header em negrito branco com background colorido
    header_fill = PatternFill(start_color=cor_hex, end_color=cor_hex,
                              fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")


def _auto_ajustar_colunas(ws) -> None:
    """Ajusta largura das colunas com base no conteudo."""
    try:
        from openpyxl.utils import get_column_letter
    except ImportError:
        return
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val = cell.value
            if val is not None:
                try:
                    l = len(str(val))
                    if l > max_len:
                        max_len = l
                except Exception:
                    pass
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 40)


def _detectar_colunas(df: pd.DataFrame) -> tuple:
    """Retorna (money_cols, pct_cols) indices 1-based para openpyxl."""
    money_cols = []
    pct_cols = []
    for i, col in enumerate(df.columns, start=1):
        if _is_pct_column(col):
            pct_cols.append(i)
        elif _is_money_column(col):
            money_cols.append(i)
    return money_cols, pct_cols


def exportar_relatorio_xlsx(
    output_path: str | Path,
    capa: Optional[Dict[str, Any]] = None,
    dimensionamento: Optional[pd.DataFrame] = None,
    financeiro: Optional[pd.DataFrame] = None,
    origem_energia: Optional[pd.DataFrame] = None,
    origem_perdas: Optional[pd.DataFrame] = None,
    premissas_perdas: Optional[pd.DataFrame] = None,
    hipoteses: Optional[pd.DataFrame] = None,
) -> Path:
    """Exporta relatorio XLSX multi-aba com formatacao profissional.

    Parameters
    ----------
    output_path : str or Path
        Caminho de saida (.xlsx).
    capa : dict, optional
        Pares chave/valor para aba "Capa" (titulo, data, autor, etc.).
    dimensionamento, financeiro, origem_energia, origem_perdas,
    premissas_perdas, hipoteses : pd.DataFrame, optional
        Dataframes para cada aba. Ausentes nao geram aba.

    Returns
    -------
    Path
        Caminho do arquivo gerado.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        import openpyxl
    except ImportError:
        raise RuntimeError(
            "openpyxl nao disponivel — pip install openpyxl") from None

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        # --- Capa ---
        if capa is not None:
            df_capa = pd.DataFrame(list(capa.items()), columns=["Campo", "Valor"])
            df_capa.to_excel(writer, sheet_name="Capa", index=False)

        sheets_data = [
            ("Dimensionamento",  dimensionamento),
            ("Financeiro",       financeiro),
            ("Origem_Energia",   origem_energia),
            ("Origem_Perdas",    origem_perdas),
            ("Premissas_Perdas", premissas_perdas),
            ("Hipoteses",        hipoteses),
        ]
        for nome, df in sheets_data:
            if df is None or len(df) == 0:
                continue
            df.to_excel(writer, sheet_name=nome, index=False)

    # --- Aplicar formatacao via openpyxl ---
    wb = openpyxl.load_workbook(out)

    # Capa
    if "Capa" in wb.sheetnames:
        ws = wb["Capa"]
        _aplicar_estilo_aba(ws, COR_ABA["Capa"])
        _auto_ajustar_colunas(ws)

    # Demais
    for nome, df in sheets_data:
        if nome not in wb.sheetnames:
            continue
        ws = wb[nome]
        _aplicar_estilo_aba(ws, COR_ABA[nome])
        money_cols, pct_cols = _detectar_colunas(df)
        _aplicar_formato_currency(ws, money_cols)
        _aplicar_formato_pct(ws, pct_cols)
        _auto_ajustar_colunas(ws)

    wb.save(out)
    return out


def construir_capa_padrao(
    titulo: str = "TCC — Sistema Hibrido para Flutuantes Rio Negro",
    autor: str = "Gabriel Queiroz",
    instituicao: str = "Universidade Estadual do Amazonas (UEA)",
    data_relatorio: Optional[str] = None,
) -> Dict[str, Any]:
    """Capa padrao para o relatorio do TCC."""
    if data_relatorio is None:
        from datetime import datetime
        data_relatorio = datetime.now().strftime("%d/%m/%Y")
    return {
        "Titulo": titulo,
        "Autor": autor,
        "Instituicao": instituicao,
        "Data": data_relatorio,
        "Versao do codigo": "post-comparacao-amigo",
        "Solver MILP": "scipy.milp / linprog (HiGHS)",
        "Linguagem": "Python 3.12",
    }


def construir_hipoteses_padrao() -> pd.DataFrame:
    """Tabela de hipoteses gerais do estudo."""
    return pd.DataFrame([
        {"Categoria": "Geografia", "Hipotese": "Latitude -3.1, Longitude -60.0 (Manaus)",
         "Justificativa": "Flutuantes do Rio Negro nos arredores"},
        {"Categoria": "Demanda", "Hipotese": "3 cenarios (A=posto, B=moradia, C=restaurante)",
         "Justificativa": "Representam usos tipicos de flutuantes amazonicos"},
        {"Categoria": "Motor", "Hipotese": "MWM D229-6 (aspirado, 6 cil, 102x120 mm)",
         "Justificativa": "Dossier do motor utilizado nos flutuantes locais"},
        {"Categoria": "Bateria", "Hipotese": "LFP DoD=80%, 6000 ciclos, T=27.3 C (Arrhenius)",
         "Justificativa": "LFP eh standard maritimo; Manaus afeta calendario"},
        {"Categoria": "FV", "Hipotese": "TOPCon 21.5%, NOCT 45 C, PR x 1.07 (Rio Negro)",
         "Justificativa": "Resfriamento natural sobre agua eleva PR"},
        {"Categoria": "Diesel", "Hipotese": "S-500 ANP, escalacao real 2% a.a.",
         "Justificativa": "Tendencia historica IPCA + premio energetico"},
        {"Categoria": "Horizonte", "Hipotese": "15 anos (base), 10/25 sensibilidade",
         "Justificativa": "Vida util de bateria/inversor; flutuante em ambiente agressivo"},
        {"Categoria": "Taxa desconto", "Hipotese": "8% a.a. real",
         "Justificativa": "Taxa real para projetos energeticos em condicoes amazonicas"},
        {"Categoria": "CO2", "Hipotese": "Custo social R$ 250/ton + creditos opcionais",
         "Justificativa": "Custo social interno + receita externa (mercado regulado)"},
    ])


if __name__ == "__main__":
    # Demonstracao com dados minimos
    capa = construir_capa_padrao()
    dim = pd.DataFrame({
        "cenario": ["A", "B", "C"],
        "FV_kWp": [7.77, 1.58, 5.83],
        "BAT_kWh": [20.64, 8.88, 16.65],
        "CAPEX_R": [86_900, 31_900, 74_900],
    })
    fin = pd.DataFrame({
        "cenario": ["A", "B", "C"],
        "VPL_R": [657_700, 352_000, 580_800],
        "TIR_aa": [0.23, 0.18, 0.21],
        "IBC": [7.6, 11.0, 7.7],
        "status_financeiro": ["Viavel", "Viavel", "Viavel"],
    })
    hip = construir_hipoteses_padrao()
    path = exportar_relatorio_xlsx(
        "outputs/tabelas/RELATORIO_TCC.xlsx",
        capa=capa,
        dimensionamento=dim,
        financeiro=fin,
        hipoteses=hip,
    )
    print(f"Relatorio gerado: {path}")
