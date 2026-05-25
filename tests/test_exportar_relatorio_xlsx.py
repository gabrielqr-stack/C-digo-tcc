"""Testes do exportador Excel formatado."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from exportar_relatorio_xlsx import (COR_ABA, _detectar_colunas,
                                       _is_money_column, _is_pct_column,
                                       construir_capa_padrao,
                                       construir_hipoteses_padrao,
                                       exportar_relatorio_xlsx)


class TestDeteccaoColunas:
    def test_detecta_moeda(self):
        assert _is_money_column("CAPEX_R")
        assert _is_money_column("VPL_R")
        assert _is_money_column("preco_diesel_R_L")
        assert _is_money_column("custo_R_ano")
        assert not _is_money_column("FV_kWp")

    def test_detecta_pct(self):
        assert _is_pct_column("fracao_renovavel")
        assert _is_pct_column("frac_pct")
        assert _is_pct_column("TIR_aa")
        assert not _is_pct_column("CAPEX_R")

    def test_detectar_colunas_indices(self):
        df = pd.DataFrame({
            "nome": ["A"],
            "CAPEX_R": [100.0],
            "fracao_renov": [0.5],
        })
        money, pct = _detectar_colunas(df)
        assert 2 in money  # CAPEX_R
        assert 3 in pct    # fracao_renov


class TestExportar:
    def test_gera_arquivo(self, tmp_path: Path):
        out = tmp_path / "test.xlsx"
        dim = pd.DataFrame({"cen": ["A"], "FV_kWp": [5.0]})
        result = exportar_relatorio_xlsx(out, dimensionamento=dim)
        assert result.exists()
        assert result.suffix == ".xlsx"

    def test_capa_aba_presente(self, tmp_path: Path):
        out = tmp_path / "test.xlsx"
        capa = construir_capa_padrao()
        exportar_relatorio_xlsx(out, capa=capa)
        import openpyxl
        wb = openpyxl.load_workbook(out)
        assert "Capa" in wb.sheetnames

    def test_todas_abas_quando_dados_completos(self, tmp_path: Path):
        out = tmp_path / "test.xlsx"
        exportar_relatorio_xlsx(
            out,
            capa=construir_capa_padrao(),
            dimensionamento=pd.DataFrame({"a": [1]}),
            financeiro=pd.DataFrame({"b": [2]}),
            origem_energia=pd.DataFrame({"c": [3]}),
            origem_perdas=pd.DataFrame({"d": [4]}),
            premissas_perdas=pd.DataFrame({"e": [5]}),
            hipoteses=construir_hipoteses_padrao(),
        )
        import openpyxl
        wb = openpyxl.load_workbook(out)
        abas_esperadas = ["Capa", "Dimensionamento", "Financeiro",
                          "Origem_Energia", "Origem_Perdas",
                          "Premissas_Perdas", "Hipoteses"]
        for aba in abas_esperadas:
            assert aba in wb.sheetnames

    def test_aba_dataframe_vazio_nao_gera(self, tmp_path: Path):
        out = tmp_path / "test.xlsx"
        exportar_relatorio_xlsx(
            out,
            dimensionamento=pd.DataFrame({"a": [1]}),
            financeiro=pd.DataFrame(),  # vazio
        )
        import openpyxl
        wb = openpyxl.load_workbook(out)
        assert "Dimensionamento" in wb.sheetnames
        assert "Financeiro" not in wb.sheetnames

    def test_cor_aba_aplicada(self, tmp_path: Path):
        out = tmp_path / "test.xlsx"
        exportar_relatorio_xlsx(
            out, dimensionamento=pd.DataFrame({"x": [1]}))
        import openpyxl
        wb = openpyxl.load_workbook(out)
        ws = wb["Dimensionamento"]
        # tabColor deve estar definido com hex de COR_ABA
        assert ws.sheet_properties.tabColor is not None


class TestCapa:
    def test_estrutura(self):
        c = construir_capa_padrao()
        assert "Titulo" in c
        assert "Autor" in c
        assert "Data" in c

    def test_autor_customizado(self):
        c = construir_capa_padrao(autor="Outro Autor")
        assert c["Autor"] == "Outro Autor"


class TestHipoteses:
    def test_estrutura(self):
        h = construir_hipoteses_padrao()
        assert "Categoria" in h.columns
        assert "Hipotese" in h.columns
        assert "Justificativa" in h.columns
        assert len(h) > 0
