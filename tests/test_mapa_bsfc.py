"""Testes do mapa BSFC 0D dinamico — acoplamento motor_0d <-> diesel."""
from __future__ import annotations

import pandas as pd
import pytest

from fontes_renovaveis import ModeloGeradorDiesel
from motor_0d import (carregar_mapa_bsfc_com_cache, construir_mapa_bsfc,
                      simular_motor_em_lambda)


@pytest.fixture(scope="module")
def mapa_real():
    """Mapa BSFC gerado uma vez para todos os testes (cacheia em outputs)."""
    return carregar_mapa_bsfc_com_cache(verbose=False)


# ─── Simular motor em lambda ────────────────────────────────────────────
class TestSimularEmLambda:
    def test_lambda_baixo_potencia_alta(self):
        """Lambda 1.3 (plena carga) > lambda 3.0 (carga parcial)."""
        r_alto = simular_motor_em_lambda(1.3, d_theta=1.0)
        r_baixo = simular_motor_em_lambda(3.0, d_theta=1.0)
        assert r_alto.potencia_kW > r_baixo.potencia_kW

    def test_lambda_alto_bsfc_pior(self):
        """Cargas baixas (lambda alto) tem BSFC maior — curva U."""
        r_alto = simular_motor_em_lambda(1.3, d_theta=1.0)
        r_baixo = simular_motor_em_lambda(4.0, d_theta=1.0)
        assert r_baixo.bsfc_g_kWh > r_alto.bsfc_g_kWh


# ─── Construcao do mapa ─────────────────────────────────────────────────
class TestConstruirMapa:
    def test_estrutura_dataframe(self, mapa_real):
        assert isinstance(mapa_real, pd.DataFrame)
        for col in ["lambda_ar", "P_kW", "load_frac", "BSFC_g_kWh",
                    "eta_termica_pct", "NOx_ppm", "CO2_g_kWh"]:
            assert col in mapa_real.columns

    def test_ordenado_por_load_crescente(self, mapa_real):
        """load_frac deve estar em ordem crescente."""
        loads = mapa_real["load_frac"].to_numpy()
        for i in range(len(loads) - 1):
            assert loads[i] < loads[i + 1]

    def test_load_frac_maximo_eh_1(self, mapa_real):
        """Por construcao, o maior P_kW define load_frac=1.0."""
        assert mapa_real["load_frac"].max() == pytest.approx(1.0)

    def test_bsfc_minimo_em_plena_carga(self, mapa_real):
        """BSFC tipicamente eh minimo em plena carga (curva U)."""
        idx_max_load = mapa_real["load_frac"].idxmax()
        bsfc_plena = mapa_real.loc[idx_max_load, "BSFC_g_kWh"]
        bsfc_min = mapa_real["BSFC_g_kWh"].min()
        # Plena carga deve coincidir com BSFC minimo (margem 5%)
        assert bsfc_plena == pytest.approx(bsfc_min, rel=0.05)

    def test_attrs_metadata(self, mapa_real):
        """DataFrame.attrs deve conter P_max_kW e lambdas_simulados."""
        assert "P_max_kW" in mapa_real.attrs
        assert mapa_real.attrs["P_max_kW"] > 0
        assert "lambdas_simulados" in mapa_real.attrs


# ─── Cache pickle ───────────────────────────────────────────────────────
class TestCache:
    def test_carregar_mesmo_resultado(self, mapa_real, tmp_path):
        """Carregar duas vezes deve retornar o mesmo DataFrame (cache hit)."""
        cache_path = tmp_path / "mapa.pkl"
        m1 = carregar_mapa_bsfc_com_cache(
            cache_path=str(cache_path), forcar_regenerar=True)
        m2 = carregar_mapa_bsfc_com_cache(
            cache_path=str(cache_path), forcar_regenerar=False)
        pd.testing.assert_frame_equal(m1, m2)

    def test_forcar_regenerar(self, tmp_path):
        """forcar_regenerar=True ignora cache existente."""
        cache_path = tmp_path / "mapa.pkl"
        m1 = carregar_mapa_bsfc_com_cache(
            cache_path=str(cache_path), forcar_regenerar=True,
            lambdas=[1.3, 2.0])
        assert cache_path.exists()
        # Forca regenerar com lambdas diferentes
        m2 = carregar_mapa_bsfc_com_cache(
            cache_path=str(cache_path), forcar_regenerar=True,
            lambdas=[1.3, 1.5, 2.0])
        assert len(m2) == 3
        assert len(m1) == 2


# ─── Interpolacao do ModeloGeradorDiesel ────────────────────────────────
class TestInterpolacao:
    def test_fallback_sem_mapa(self):
        """Sem mapa, usa curva U fenomenologica (backward compat)."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4)
        b_full = ger.bsfc_carga_parcial(1.0)
        b_30 = ger.bsfc_carga_parcial(0.30)
        # Curva U fenomenologica: bsfc(load) = 218.4 * (1 + 0.6*(1-load)^2)
        assert b_full == pytest.approx(218.4)
        assert b_30 == pytest.approx(218.4 * 1.294, rel=0.01)

    def test_com_mapa_interpola(self, mapa_real):
        """Com mapa, interpola pontos do 0D."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4,
                                   mapa_bsfc=mapa_real)
        # BSFC em plena carga deve coincidir com BSFC do ponto load_frac=1
        b_full_mapa = ger.bsfc_carga_parcial(1.0)
        idx = mapa_real["load_frac"].idxmax()
        b_full_esperado = mapa_real.loc[idx, "BSFC_g_kWh"]
        assert b_full_mapa == pytest.approx(b_full_esperado)

    def test_com_mapa_difere_de_fenomen(self, mapa_real):
        """Mapa 0D deve dar BSFC diferente da curva U em carga parcial."""
        ger_fenom = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4)
        ger_mapa = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4,
                                        mapa_bsfc=mapa_real)
        # Em 50% de carga, fenom usa 218.4*1.15=251 g/kWh; mapa 0D dara
        # algo diferente (mais alto na pratica, ~257)
        b_fenom = ger_fenom.bsfc_carga_parcial(0.5)
        b_mapa = ger_mapa.bsfc_carga_parcial(0.5)
        assert b_mapa != pytest.approx(b_fenom, abs=0.5)

    def test_consumo_litros_hora_com_mapa(self, mapa_real):
        """Quando carga > 0, retorna consumo positivo coerente com mapa."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4,
                                   mapa_bsfc=mapa_real)
        L_h = ger.consumo_litros_hora(50.0)  # operando em 50% carga
        assert L_h > 0
        # Sanity: BSFC ~250 g/kWh, 50 kW -> 12.5 kg/h -> ~15 L/h
        assert 10.0 < L_h < 25.0

    def test_carga_zero_consumo_zero(self, mapa_real):
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4,
                                   mapa_bsfc=mapa_real)
        assert ger.consumo_litros_hora(0.0) == 0.0

    def test_satura_no_pot_minima(self, mapa_real):
        """Pot abaixo de pot_minima_frac satura em pot_minima_frac (30%)."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4,
                                   mapa_bsfc=mapa_real,
                                   pot_minima_frac=0.30)
        # 10% (abaixo do limite) deve usar BSFC em 30%, nao em 10%
        b_10 = ger.bsfc_carga_parcial(0.10)
        b_30 = ger.bsfc_carga_parcial(0.30)
        assert b_10 == pytest.approx(b_30)
