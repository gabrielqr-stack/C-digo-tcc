"""Testes do MILP estocastico com cenarios meteorologicos probabilisticos."""
import pytest

from cenarios import construir_cenarios
from exergoeconomia import ParametrosExergoEconomicos
from meteorologia import gerar_tmy_manaus
from otimizacao import otimizar_cenario
from otimizacao_estocastica import (CenarioMeteo, cenarios_meteo_default,
                                     otimizar_estocastico_sazonal,
                                     _validar_probabilidades)


@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


class TestCenariosDefault:
    def test_probabilidades_somam_1(self):
        ces = cenarios_meteo_default()
        soma = sum(c.probabilidade for c in ces)
        assert soma == pytest.approx(1.0, abs=1e-6)

    def test_quatro_cenarios(self):
        ces = cenarios_meteo_default()
        assert len(ces) == 4
        nomes = [c.nome for c in ces]
        assert "normal" in nomes
        assert "umido_extremo" in nomes
        assert "seco_extremo" in nomes


class TestValidacao:
    def test_probabilidades_negativas_levantam(self):
        ces = [
            CenarioMeteo("a", -0.1),
            CenarioMeteo("b", 1.1),
        ]
        with pytest.raises(ValueError, match="negativa"):
            _validar_probabilidades(ces)

    def test_probabilidades_nao_somam_1_levantam(self):
        ces = [
            CenarioMeteo("a", 0.3),
            CenarioMeteo("b", 0.3),
        ]
        with pytest.raises(ValueError, match="somar"):
            _validar_probabilidades(ces)


class TestOtimizacaoEstocastica:
    def test_resolve_status_ok(self, cens, meteo, p_eco):
        r = otimizar_estocastico_sazonal(
            cens['A'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07)
        assert r.status == "OK"
        assert r.kWp_FV > 0
        assert r.kWh_BAT > 0
        assert r.tempo_solver_s < 30.0

    def test_n_cenarios_padroes(self, cens, meteo, p_eco):
        r = otimizar_estocastico_sazonal(
            cens['B'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07)
        assert r.n_cenarios == 4

    def test_dimensiona_maior_que_deterministico(self, cens, meteo, p_eco):
        """Optimization sob incerteza tende a dimensionar maior (robustez).

        Espera-se que o sizing estocastico seja >= deterministico pois o
        custo da incerteza eh capturado.
        """
        r_est = otimizar_estocastico_sazonal(
            cens['A'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07)
        r_det = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                                  bonus_PR_fv=1.07)
        # Pelo menos uma das capacidades deve ser maior
        # (rigoroso: total kWp+kWh ponderado)
        assert (r_est.kWp_FV + r_est.kWh_BAT * 0.1) >= \
               (r_det.kWp_FV + r_det.kWh_BAT * 0.1) - 1.0

    def test_resultados_por_cenario(self, cens, meteo, p_eco):
        r = otimizar_estocastico_sazonal(
            cens['A'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07)
        # Cada cenario tem seu custo OPEX e fracao renovavel
        ces = cenarios_meteo_default()
        for cm in ces:
            assert cm.nome in r.custo_por_cenario_R
            assert cm.nome in r.E_diesel_por_cenario_kWh
            assert cm.nome in r.fracao_renovavel_por_cenario
            assert 0.0 <= r.fracao_renovavel_por_cenario[cm.nome] <= 1.0

    def test_cenarios_customizados(self, cens, meteo, p_eco):
        """Permite passar cenarios meteo customizados."""
        custom = [
            CenarioMeteo("baseline", 0.7, ghi_mult=1.0, demanda_mult=1.0),
            CenarioMeteo("estiagem", 0.3, ghi_mult=1.15, demanda_mult=1.2),
        ]
        r = otimizar_estocastico_sazonal(
            cens['A'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07,
            cenarios_meteo=custom)
        assert r.status == "OK"
        assert r.n_cenarios == 2
        assert "baseline" in r.custo_por_cenario_R
        assert "estiagem" in r.custo_por_cenario_R
