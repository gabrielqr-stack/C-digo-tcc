"""Testes para fluxos_decompostos.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxos_decompostos import decompor_fluxos_horarios, sumario_origem_energia


def _perfil_dummy(n: int = 24) -> pd.DataFrame:
    """Perfil minimal valido para teste — 24 horas (1 dia)."""
    return pd.DataFrame({
        "hora": np.arange(n),
        "carga_kW": [3.0] * n,
        "Y_fv_disp_kW": [0.0] * 6 + [5.0] * 12 + [0.0] * 6,
        "E_fv_uso_kWh":  [0.0] * 6 + [3.0] * 12 + [0.0] * 6,
        "E_dsl_kWh":     [3.0] * 6 + [0.0] * 12 + [3.0] * 6,
        "Q_carga_kWh":   [0.0] * 24,
        "Q_desc_kWh":    [0.0] * 24,
        "SoC_kWh":       [0.0] * 24,
        "ENS_kWh":       [0.0] * 24,
    })


class TestDecomporFluxos:
    def test_estrutura_retorna_dataframe(self):
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        assert isinstance(out, pd.DataFrame)
        for col in ["E_fv_load_kWh", "E_fv_bat_kWh", "E_dsl_load_kWh",
                    "E_dsl_bat_kWh", "E_bat_load_kWh", "curtailment_fv_kWh"]:
            assert col in out.columns

    def test_fv_prioriza_carga(self):
        """Quando FV cobre 100% da carga e Q_carga=0, todo FV vai pra carga."""
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        # Horas com FV (6-17): FV=3, carga=3, Q_carga=0 → FV→load=3, FV→bat=0
        for h in range(6, 18):
            assert out["E_fv_load_kWh"].iloc[h] == pytest.approx(3.0)
            assert out["E_fv_bat_kWh"].iloc[h] == pytest.approx(0.0)

    def test_diesel_preenche_quando_sem_fv(self):
        """Horas sem FV, DSL=3 cobre toda carga."""
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        for h in list(range(0, 6)) + list(range(18, 24)):
            assert out["E_dsl_load_kWh"].iloc[h] == pytest.approx(3.0)
            assert out["E_dsl_bat_kWh"].iloc[h] == pytest.approx(0.0)

    def test_conservacao_fv(self):
        """E_fv_load + E_fv_bat + curtailment = E_fv_uso (sempre)."""
        df = _perfil_dummy()
        # Forca um caso com Q_carga > 0 para gerar E_fv_bat
        df.loc[6:11, "E_fv_uso_kWh"] = 5.0  # mais FV que carga
        df.loc[6:11, "Q_carga_kWh"] = 1.0   # bat aceita 1 kWh
        out = decompor_fluxos_horarios(df)
        total = (out["E_fv_load_kWh"] + out["E_fv_bat_kWh"]
                 + out["curtailment_fv_kWh"])
        assert np.allclose(total.values, df["E_fv_uso_kWh"].values, atol=1e-9)

    def test_conservacao_dsl(self):
        """E_dsl_load + E_dsl_bat = E_dsl (sempre)."""
        df = _perfil_dummy()
        df.loc[6:11, "Q_carga_kWh"] = 2.0
        df.loc[6:11, "E_dsl_kWh"] = 2.0
        out = decompor_fluxos_horarios(df)
        total = out["E_dsl_load_kWh"] + out["E_dsl_bat_kWh"]
        assert np.allclose(total.values, df["E_dsl_kWh"].values, atol=1e-9)

    def test_balanco_carga(self):
        """Em cada hora: E_fv_load + E_dsl_load + E_bat_load + ENS = carga."""
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        supply = (out["E_fv_load_kWh"] + out["E_dsl_load_kWh"]
                  + out["E_bat_load_kWh"] + out["ENS_kWh"])
        assert np.allclose(supply.values, df["carga_kW"].values, atol=1e-9)


class TestSumarioOrigem:
    def test_estrutura_retorna_dataframe(self):
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        sumario = sumario_origem_energia(out)
        assert isinstance(sumario, pd.DataFrame)
        assert "Origem" in sumario.columns
        assert "Destino" in sumario.columns
        assert "Energia_kWh_ano" in sumario.columns

    def test_total_energia_servida_aproxima_consumo(self):
        """Soma de E_*_load + E_bat_load ~ carga total (excluindo ENS)."""
        df = _perfil_dummy()
        out = decompor_fluxos_horarios(df)
        sumario = sumario_origem_energia(out)
        # Soma das linhas com destino=Carga (exclui ENS e curtailment)
        para_carga = sumario.loc[sumario["Destino"] == "Carga", "Energia_kWh_ano"].sum()
        consumo_total = df["carga_kW"].sum()
        assert para_carga == pytest.approx(consumo_total, rel=1e-3)
