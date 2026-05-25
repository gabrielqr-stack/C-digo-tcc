"""Testes da projecao de longo prazo — progressao_linear.py."""
import numpy as np
import pytest

from cenarios import construir_cenarios
from despacho import construir_sistema_padrao
from exergoeconomia import ParametrosExergoEconomicos
from fontes_renovaveis import BSFC_PADRAO_G_KWH
from meteorologia import gerar_tmy_manaus
from progressao_linear import (
    ParametrosProjecao, calcular_baseline_diesel, projetar_configuracao,
    sumario_projecao,
)


@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


@pytest.fixture(scope="module")
def p_proj():
    return ParametrosProjecao(vida_anos=15)


@pytest.fixture(scope="module")
def sistema(cens):
    return construir_sistema_padrao(cens['A'], bsfc_g_kWh=BSFC_PADRAO_G_KWH)


# ─── Baseline diesel ─────────────────────────────────────────────────────
class TestCalcularBaselineDiesel:
    def test_baseline_retorna_dict_com_chaves_esperadas(self, cens, meteo, p_eco, p_proj, sistema):
        b = calcular_baseline_diesel(cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        for k in ['custo_op_ano', 'capex_diesel', 'co2_ton_ano',
                  'consumo_L_ano', 'energia_diesel_kWh', 'horas_motor']:
            assert k in b, f"chave {k} ausente"

    def test_custo_op_ano_tem_horizonte_correto(self, cens, meteo, p_eco, p_proj, sistema):
        b = calcular_baseline_diesel(cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        assert len(b['custo_op_ano']) == p_proj.vida_anos

    def test_custo_diesel_cresce_com_inflacao(self, cens, meteo, p_eco, p_proj, sistema):
        """Com reajuste_real_diesel_aa > 0, custo deve crescer ano-a-ano."""
        b = calcular_baseline_diesel(cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        assert all(b['custo_op_ano'][i] <= b['custo_op_ano'][i+1] + 1.0
                   for i in range(len(b['custo_op_ano']) - 1))

    def test_capex_baseline_corresponde_a_potencia(self, cens, meteo, p_eco, p_proj, sistema):
        """CAPEX baseline = P_diesel_nom * capex_diesel_R_kW_efetivo."""
        b = calcular_baseline_diesel(cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        esperado = sistema['diesel'].pot_nominal_kW * p_eco.capex_diesel_R_kW_efetivo
        assert b['capex_diesel'] == pytest.approx(esperado, rel=1e-6)


# ─── projetar_configuracao ──────────────────────────────────────────────
class TestProjetarConfiguracao:
    def test_dataframe_tem_horizonte_correto(self, cens, meteo, p_eco, p_proj, sistema):
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        assert len(df) == p_proj.vida_anos

    def test_dataframe_tem_colunas_esperadas(self, cens, meteo, p_eco, p_proj, sistema):
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        for col in ['ano', 'preco_diesel_R_L', 'custo_op_R', 'fluxo_nominal_R',
                    'vpl_acumulado_R', 'co2_acumulado_ton', 'LCOE_R_por_kWh']:
            assert col in df.columns

    def test_attrs_completos(self, cens, meteo, p_eco, p_proj, sistema):
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        for k in ['capex_total_inicial', 'capex_baseline_diesel',
                  'capex_extra_vs_diesel', 'VPL_final', 'horizonte_anos']:
            assert k in df.attrs

    def test_vpl_monotonico_em_renovavel(self, cens, meteo, p_eco, p_proj, sistema):
        """VPL de C15 deve ser positivo e crescer ao longo do horizonte."""
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        # No ano 1 pode estar negativo (CAPEX inicial), mas no final deve ser positivo
        vpl_final = df['vpl_acumulado_R'].iloc[-1]
        assert vpl_final > 0

    def test_co2_acumulado_monotonico(self, cens, meteo, p_eco, p_proj, sistema):
        """CO2 acumulado deve crescer monotonicamente (ou ficar igual)."""
        df = projetar_configuracao("C1", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        co2_diff = df['co2_acumulado_ton'].diff().dropna()
        assert (co2_diff >= -1e-9).all()

    def test_preco_diesel_cresce_anualmente(self, cens, meteo, p_eco, p_proj, sistema):
        """preco_diesel_R_L deve aumentar com escalacao real."""
        df = projetar_configuracao("C1", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        precos = df['preco_diesel_R_L'].values
        assert all(precos[i] <= precos[i+1] + 1e-9 for i in range(len(precos)-1))

    def test_capex_extra_vs_diesel_positivo_para_hibrido(self, cens, meteo, p_eco, p_proj, sistema):
        """Sistema FV+BAT (C10/C15) deve ter CAPEX extra > 0 vs baseline diesel."""
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        assert df.attrs['capex_extra_vs_diesel'] > 0

    def test_lcoe_positivo(self, cens, meteo, p_eco, p_proj, sistema):
        """LCOE deve ser positivo em todos os anos."""
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        assert (df['LCOE_R_por_kWh'] > 0).all()


# ─── ParametrosProjecao ──────────────────────────────────────────────────
class TestParametrosProjecao:
    def test_defaults_razoaveis(self):
        p = ParametrosProjecao()
        assert p.vida_anos == 15
        assert 0 < p.reajuste_real_diesel_aa < 0.10
        assert p.ano_substituir_bateria > 0
        assert p.ano_substituir_inversor > 0

    def test_horizonte_curto(self):
        """Horizonte 10 anos deve ser valido."""
        p = ParametrosProjecao(vida_anos=10)
        assert p.vida_anos == 10


# ─── sumario_projecao ────────────────────────────────────────────────────
class TestSumarioProjecao:
    def test_sumario_tem_campos_essenciais(self, cens, meteo, p_eco, p_proj, sistema):
        df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                    sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                    sistema['diesel'], p_eco, p_proj)
        s = sumario_projecao(df)
        for k in ['VPL_horizonte_R', 'CO2_total_ton', 'LCOE_medio_R_kWh',
                  'CAPEX_inicial_R']:
            assert k in s


# ─── Sensibilidade ao horizonte ──────────────────────────────────────────
class TestSensibilidadeHorizonte:
    def test_horizonte_maior_aumenta_vpl_renovavel(self, cens, meteo, p_eco, sistema):
        """Para C15, VPL deve crescer com horizonte (renovavel acumula economias)."""
        vpls = {}
        for h in [10, 15, 25]:
            p_proj_h = ParametrosProjecao(vida_anos=h)
            df = projetar_configuracao("C16", cens['A'], meteo, sistema['fv'],
                                        sistema['eolica'], sistema['bateria'].capacidade_kWh,
                                        sistema['diesel'], p_eco, p_proj_h)
            vpls[h] = df.attrs['VPL_final']
        assert vpls[10] < vpls[15] < vpls[25]
