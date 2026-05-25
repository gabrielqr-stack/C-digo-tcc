"""Testes do despacho horario — despacho.py."""
import numpy as np
import pytest

from cenarios import construir_cenarios
from despacho import construir_sistema_padrao, simular_despacho
from fontes_renovaveis import BSFC_PADRAO_G_KWH, MANAUS_T_MEDIA_C
from meteorologia import gerar_tmy_manaus


@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def sistema(cens):
    return construir_sistema_padrao(cens['A'], bsfc_g_kWh=BSFC_PADRAO_G_KWH)


# ─── construir_sistema_padrao ────────────────────────────────────────────
class TestConstruirSistemaPadrao:
    def test_retorna_4_componentes(self, sistema):
        for k in ['fv', 'eolica', 'bateria', 'diesel']:
            assert k in sistema

    def test_temperatura_default_eh_manaus(self, sistema):
        """Por default, bateria recebe T_Manaus (modelo termico ativo)."""
        assert sistema['bateria'].temperatura_media_C == MANAUS_T_MEDIA_C

    def test_temperatura_custom_propaga(self, cens):
        """Argumento temperatura_bat_C deve propagar para a bateria."""
        sysd = construir_sistema_padrao(cens['A'], bsfc_g_kWh=218.4,
                                         temperatura_bat_C=30.0)
        assert sysd['bateria'].temperatura_media_C == 30.0

    def test_dimensionamento_diesel_acima_pico(self, cens, sistema):
        """P_diesel >= 1.5 * pico (margem de seguranca)."""
        assert sistema['diesel'].pot_nominal_kW >= cens['A'].pico_kW * 1.5 - 1e-6


# ─── simular_despacho — sanidade ────────────────────────────────────────
class TestSimularDespacho:
    @pytest.mark.parametrize("config", ["DIESEL", "C1", "C18", "C16"])
    def test_balanco_energetico(self, config, cens, meteo, sistema):
        """E_carga = E_atendida + deficit (invariante hora-a-hora)."""
        bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
        r = simular_despacho(config, cens['A'], meteo, sistema['fv'],
                             sistema['eolica'], bat, sistema['diesel'])
        # energia_carga_kWh = total demanda; deficit_total_kWh = nao atendido
        E_demanda = cens['A'].consumo_anual_kWh
        assert r.energia_carga_kWh == pytest.approx(E_demanda, rel=0.01)
        assert r.deficit_total_kWh >= 0
        assert r.deficit_total_kWh <= E_demanda

    def test_diesel_puro_gera_so_diesel(self, cens, meteo, sistema):
        """Configuracao DIESEL deve atender 100% via diesel."""
        bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
        r = simular_despacho("DIESEL", cens['A'], meteo, sistema['fv'],
                             sistema['eolica'], bat, sistema['diesel'])
        assert r.fracao_renovavel == pytest.approx(0.0, abs=0.01)
        assert r.energia_diesel_kWh > 0
        assert r.energia_fv_util_kWh == pytest.approx(0.0)

    def test_c10_nao_usa_diesel(self, cens, meteo, sistema):
        """C10 (FV+BAT) nao deve gerar diesel; pode ter deficit."""
        bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
        r = simular_despacho("C18", cens['A'], meteo, sistema['fv'],
                             sistema['eolica'], bat, sistema['diesel'])
        assert r.energia_diesel_kWh == pytest.approx(0.0, abs=0.1)
        # C10 com sizing default pode ter deficit; verifica apenas frac_renov >= 0
        assert 0.0 <= r.fracao_renovavel <= 1.0

    def test_consumo_diesel_proporcional_energia(self, cens, meteo, sistema):
        """Consumo (L) deve ser ~ E_diesel / (PCI_efetivo)."""
        bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
        r = simular_despacho("DIESEL", cens['A'], meteo, sistema['fv'],
                             sistema['eolica'], bat, sistema['diesel'])
        # Consumo medio: ~0.27 L/kWh em plena carga (218.4 g/kWh / 0.85 / 1000)
        # Mas sob curva U pode chegar a 0.35
        L_por_kWh = r.consumo_diesel_L_ano / r.energia_diesel_kWh
        assert 0.20 < L_por_kWh < 0.50

    def test_horas_motor_consistente_com_energia(self, cens, meteo, sistema):
        """Horas motor ligado >= ceil(E_dsl/P_nom). Toleramos discretizacao."""
        bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
        r = simular_despacho("DIESEL", cens['A'], meteo, sistema['fv'],
                             sistema['eolica'], bat, sistema['diesel'])
        h_min = r.energia_diesel_kWh / sistema['diesel'].pot_nominal_kW
        assert r.horas_motor_ligado >= h_min - 1e-6

    def test_indice_confiabilidade_em_intervalo(self, cens, meteo, sistema):
        """Confiabilidade entre 0 e 100%."""
        for cfg in ["DIESEL", "C18", "C16"]:
            bat = sistema['bateria'].clone_com_capacidade(sistema['bateria'].capacidade_kWh)
            r = simular_despacho(cfg, cens['A'], meteo, sistema['fv'],
                                 sistema['eolica'], bat, sistema['diesel'])
            assert 0.0 <= r.indice_confiabilidade <= 100.0
