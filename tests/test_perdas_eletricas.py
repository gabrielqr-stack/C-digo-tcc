"""Testes da camada de perdas eletricas pos-processamento."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from perdas_eletricas import (LOSS_FACTORS_DEFAULT, aplicar_perdas_a_fluxos,
                              effective_loss_factor, tabela_origem_perdas,
                              tabela_premissas_perdas)


class TestEffectiveLossFactor:
    def test_caminho_valido(self):
        f = effective_loss_factor("solar_direct")
        assert f == LOSS_FACTORS_DEFAULT["solar_direct"]

    def test_caminho_invalido_retorna_1(self):
        f = effective_loss_factor("invalido")
        assert f == 1.0

    def test_battery_to_load_eh_1(self):
        """ETA_DIS ja esta no LP — battery_to_load deve ser 1.0."""
        f = effective_loss_factor("battery_to_load")
        assert f == 1.0

    def test_transformador_multiplicativo(self):
        f_sem = effective_loss_factor("solar_direct", use_transformer=False)
        f_com = effective_loss_factor("solar_direct", use_transformer=True)
        assert f_com < f_sem
        assert f_com == pytest.approx(
            f_sem * LOSS_FACTORS_DEFAULT["transformer"])

    def test_factors_customizados(self):
        custom = {"solar_direct": 0.50}
        f = effective_loss_factor("solar_direct", factors=custom)
        assert f == 0.50


class TestAplicarPerdas:
    def test_estrutura_retorna_dict(self):
        fluxos = {"fv_load_kWh": 1000.0}
        out = aplicar_perdas_a_fluxos(fluxos)
        assert "fv_load_kWh_efetivo" in out
        assert "fv_load_kWh_perda" in out
        assert "total_perdas_kWh" in out

    def test_perda_proporcional_ao_fator(self):
        fluxos = {"fv_load_kWh": 1000.0}
        out = aplicar_perdas_a_fluxos(fluxos)
        # solar_direct = 0.99 -> perda 1%
        assert out["fv_load_kWh_efetivo"] == pytest.approx(990.0)
        assert out["fv_load_kWh_perda"] == pytest.approx(10.0)

    def test_battery_to_load_sem_perda(self):
        fluxos = {"bat_load_kWh": 500.0}
        out = aplicar_perdas_a_fluxos(fluxos)
        # battery_to_load = 1.0 (zero perda extra)
        assert out["bat_load_kWh_efetivo"] == pytest.approx(500.0)
        assert out["bat_load_kWh_perda"] == pytest.approx(0.0)

    def test_total_perdas_consistente(self):
        fluxos = {
            "fv_load_kWh": 1000.0,  # perda 1%
            "fv_bat_kWh": 500.0,    # perda 1%
            "dsl_load_kWh": 200.0,  # perda 1%
        }
        out = aplicar_perdas_a_fluxos(fluxos)
        esperado = 1000.0 * 0.01 + 500.0 * 0.01 + 200.0 * 0.01
        assert out["total_perdas_kWh"] == pytest.approx(esperado, rel=1e-6)

    def test_transformador_aumenta_perdas(self):
        fluxos = {"fv_load_kWh": 1000.0}
        sem = aplicar_perdas_a_fluxos(fluxos, use_transformer=False)
        com = aplicar_perdas_a_fluxos(fluxos, use_transformer=True)
        assert com["total_perdas_kWh"] > sem["total_perdas_kWh"]


class TestTabelas:
    def test_tabela_origem_estrutura(self):
        df = pd.DataFrame({
            "E_fv_load_kWh": [100.0] * 10,
            "E_fv_bat_kWh": [50.0] * 10,
            "E_dsl_load_kWh": [20.0] * 10,
            "E_dsl_bat_kWh": [0.0] * 10,
            "E_bat_load_kWh": [40.0] * 10,
        })
        tab = tabela_origem_perdas(df)
        assert "Caminho" in tab.columns
        assert "Energia_origem_kWh" in tab.columns
        assert "Fator_perda" in tab.columns
        assert "Energia_efetiva_kWh" in tab.columns
        assert "Perda_kWh" in tab.columns

    def test_tabela_origem_filtra_zerados(self):
        df = pd.DataFrame({
            "E_fv_load_kWh": [100.0],
            "E_fv_bat_kWh": [0.0],   # zero — nao aparece
            "E_dsl_load_kWh": [0.0],
            "E_dsl_bat_kWh": [0.0],
            "E_bat_load_kWh": [40.0],
        })
        tab = tabela_origem_perdas(df)
        caminhos = set(tab["Caminho"])
        assert "solar_direct" in caminhos
        assert "battery_to_load" in caminhos
        assert "solar_to_battery" not in caminhos

    def test_tabela_premissas_documenta(self):
        tab = tabela_premissas_perdas()
        assert "Parametro" in tab.columns
        assert "Valor" in tab.columns
        assert "Descricao" in tab.columns
        # Todos os caminhos default devem estar documentados
        params = set(tab["Parametro"])
        for caminho in LOSS_FACTORS_DEFAULT.keys():
            assert caminho in params

    def test_tabela_premissas_flag_transformador(self):
        tab = tabela_premissas_perdas(use_transformer=True)
        flag_row = tab[tab["Parametro"] == "USE_TRANSFORMER_LOSSES"]
        assert len(flag_row) == 1
        assert flag_row["Valor"].iloc[0] is True
