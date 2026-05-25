"""Testes para indicadores_financeiros.py — TIR, IBC, status, receita carbono."""
from __future__ import annotations

import pandas as pd
import pytest

from indicadores_financeiros import (calcular_ibc,
                                     calcular_indicadores_completos,
                                     calcular_tir,
                                     classificar_status_financeiro,
                                     consolidar_com_speco,
                                     formatar_relatorio_executivo,
                                     receita_carbono_anual_R)


class TestCalcularTIR:
    def test_tir_simples_10pct(self):
        # CAPEX 100 retornando 10 por ano para sempre — limite TIR = 10%
        # 10 anos com fluxo de 16,27 -> TIR = 10%
        fluxos = [-100.0] + [16.275] * 10
        tir = calcular_tir(fluxos)
        assert tir is not None
        assert tir == pytest.approx(0.10, abs=1e-3)

    def test_tir_sem_inversao_retorna_none(self):
        # Todos positivos → não existe TIR
        assert calcular_tir([100.0, 50.0, 30.0]) is None
        # Todos negativos → não existe TIR
        assert calcular_tir([-100.0, -50.0]) is None

    def test_tir_lista_vazia(self):
        assert calcular_tir([]) is None
        assert calcular_tir([-100.0]) is None

    def test_tir_25pct(self):
        # Fluxo conhecido: CAPEX=1000, 5 anos de 372, TIR ≈ 25%
        fluxos = [-1000.0] + [372.0] * 5
        tir = calcular_tir(fluxos)
        assert tir is not None
        assert tir == pytest.approx(0.25, abs=1e-3)

    def test_tir_negativa(self):
        # CAPEX 100, recupera só 80 distribuídos
        fluxos = [-100.0] + [16.0] * 5
        tir = calcular_tir(fluxos)
        assert tir is not None
        assert tir < 0  # retorna menos que investiu


class TestCalcularIBC:
    def test_ibc_acima_1_viavel(self):
        # CAPEX 100, fluxos 30 por 5 anos a 10% → VP = ~113,7 → IBC > 1
        ibc = calcular_ibc([30.0] * 5, 0.10, 100.0)
        assert ibc is not None
        assert ibc > 1.0

    def test_ibc_abaixo_1_inviavel(self):
        ibc = calcular_ibc([10.0] * 5, 0.10, 100.0)
        assert ibc is not None
        assert ibc < 1.0

    def test_ibc_capex_zero_retorna_none(self):
        assert calcular_ibc([10.0] * 5, 0.10, 0.0) is None
        assert calcular_ibc([10.0] * 5, 0.10, -10.0) is None


class TestClassificarStatus:
    def test_viavel_vpl_positivo_pb_dentro(self):
        s = classificar_status_financeiro(vpl=1000.0, payback_descontado=8.0,
                                          payback_simples=5.0, horizonte_anos=15)
        assert s == "Viavel"

    def test_marginal_paga_nominal_nao_em_vpl(self):
        s = classificar_status_financeiro(vpl=-100.0, payback_descontado=20.0,
                                          payback_simples=12.0, horizonte_anos=15)
        assert s == "Marginal"

    def test_inviavel(self):
        s = classificar_status_financeiro(vpl=-1000.0, payback_descontado=None,
                                          payback_simples=None, horizonte_anos=15)
        assert s == "Inviavel"


class TestReceitaCarbono:
    def test_receita_positiva(self):
        # 10 ton evitadas a R$200/ton → R$2000
        r = receita_carbono_anual_R(10.0, 200.0)
        assert r == pytest.approx(2000.0)

    def test_co2_negativo_zera(self):
        # Não existe receita negativa
        r = receita_carbono_anual_R(-5.0, 200.0)
        assert r == 0.0

    def test_preco_zero_zera(self):
        # Default 0 desabilita
        r = receita_carbono_anual_R(10.0, 0.0)
        assert r == 0.0

    def test_preco_negativo_zera(self):
        r = receita_carbono_anual_R(10.0, -50.0)
        assert r == 0.0


class TestIndicadoresCompletos:
    def test_estrutura_completa(self):
        ind = calcular_indicadores_completos(
            capex_extra_R=1000.0,
            fluxos_nominais_anuais=[300.0] * 5,
            taxa_desconto=0.10,
            horizonte_anos=5,
        )
        # VPL = -1000 + 300*PV(5,10%) ≈ -1000 + 1137 ≈ 137
        assert ind.VPL_R == pytest.approx(137.24, abs=1.0)
        # TIR de fluxo (-1000, +300*5) ≈ 15.24%
        assert ind.TIR_aa is not None
        assert ind.TIR_aa == pytest.approx(0.1524, abs=1e-3)
        # IBC = VP/CAPEX ≈ 1137/1000 = 1.137
        assert ind.IBC is not None
        assert ind.IBC > 1.0
        assert ind.status == "Viavel"
        assert ind.horizonte_anos == 5
        assert ind.CAPEX_R == 1000.0

    def test_projeto_inviavel(self):
        ind = calcular_indicadores_completos(
            capex_extra_R=1_000_000.0,
            fluxos_nominais_anuais=[100.0] * 5,
            taxa_desconto=0.10,
            horizonte_anos=5,
        )
        assert ind.VPL_R < 0
        assert ind.status in ("Inviavel", "Marginal")


# ─── Integracao SPECO + Financeiros ─────────────────────────────────────
class _SpecoFake:
    """Mock de AnaliseExergoEconomicaHibrido para testes de integracao."""
    def __init__(self):
        self.cenario = "A"
        self.configuracao = "C15"
        self.custo_exergia_global_R_por_kWh = 0.99
        self.LCOE_R_por_kWh = 1.05
        self.eficiencia_exergetica_global = 0.45
        self.capex_total_R = 86_900.0
        self.custo_anual_total_R = 12_500.0
        self.co2_emitido_ton_ano = 0.1
        self.deficit_anual_kWh = 0.0
        self.indice_confiabilidade_pct = 99.5


def _projecao_fake() -> pd.DataFrame:
    """DataFrame com attrs simulando saida de projetar_configuracao()."""
    df = pd.DataFrame({
        "ano": list(range(1, 16)),
        "co2_evitado_ton": [i * 0.6 for i in range(1, 16)],
    })
    df.attrs["VPL_final"] = 657_700.0
    df.attrs["TIR_aa"] = 0.23
    df.attrs["IBC"] = 7.6
    df.attrs["status_financeiro"] = "Viavel"
    df.attrs["payback_simples"] = 4.2
    df.attrs["payback_descontado"] = 5.1
    df.attrs["horizonte_anos"] = 15
    df.attrs["receita_carbono_total_R"] = 0.0
    return df


class TestConsolidarComSpeco:
    def test_estrutura_consolidada(self):
        sumario = consolidar_com_speco(_SpecoFake(), _projecao_fake())
        # SPECO
        assert sumario["c_ex_global_R_kWh"] == 0.99
        assert sumario["LCOE_R_kWh"] == 1.05
        assert sumario["eta_ex_global"] == 0.45
        assert sumario["capex_total_R"] == 86_900.0
        # Financeiros
        assert sumario["VPL_R"] == 657_700.0
        assert sumario["TIR_aa"] == 0.23
        assert sumario["IBC"] == 7.6
        assert sumario["status_financeiro"] == "Viavel"
        # Confiabilidade
        assert sumario["indice_confiabilidade_pct"] == 99.5

    def test_co2_evitado_da_projecao(self):
        sumario = consolidar_com_speco(_SpecoFake(), _projecao_fake())
        # ultima linha de co2_evitado_ton = 15 * 0.6 = 9.0
        assert sumario["CO2_evitado_total_ton"] == 9.0

    def test_co2_ausente_retorna_none(self):
        speco = _SpecoFake()
        df = pd.DataFrame({"ano": [1]})  # sem co2_evitado_ton
        df.attrs["VPL_final"] = 1000.0
        sumario = consolidar_com_speco(speco, df)
        assert sumario["CO2_evitado_total_ton"] is None


class TestFormatarRelatorio:
    def test_gera_texto(self):
        sumario = consolidar_com_speco(_SpecoFake(), _projecao_fake())
        txt = formatar_relatorio_executivo(sumario)
        assert "RELATORIO EXECUTIVO" in txt
        assert "EXERGOECONOMIA" in txt
        assert "INDICADORES FINANCEIROS" in txt
        # Verifica que valores aparecem
        assert "0.990" in txt or "0.99" in txt
        assert "Viavel" in txt
        # TIR formatada como %
        assert "23.0" in txt or "23.00" in txt

    def test_sem_tir_mostra_NA(self):
        sumario = consolidar_com_speco(_SpecoFake(), _projecao_fake())
        sumario["TIR_aa"] = None
        txt = formatar_relatorio_executivo(sumario)
        assert "N/A" in txt
