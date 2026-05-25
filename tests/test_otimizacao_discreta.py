"""Testes do MILP com dimensionamento discreto (catalogo comercial)."""
import pytest

from cenarios import construir_cenarios
from exergoeconomia import ParametrosExergoEconomicos
from meteorologia import gerar_tmy_manaus
from otimizacao_discreta import (NIVEIS_BAT_PADRAO_KWH,
                                  NIVEIS_FV_PADRAO_KWP,
                                  otimizar_discreto_sazonal)


@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


class TestNiveisPadrao:
    def test_niveis_iniciam_em_zero(self):
        assert NIVEIS_FV_PADRAO_KWP[0] == 0.0
        assert NIVEIS_BAT_PADRAO_KWH[0] == 0.0

    def test_niveis_monotonicos(self):
        assert all(NIVEIS_FV_PADRAO_KWP[i] < NIVEIS_FV_PADRAO_KWP[i+1]
                   for i in range(len(NIVEIS_FV_PADRAO_KWP) - 1))
        assert all(NIVEIS_BAT_PADRAO_KWH[i] < NIVEIS_BAT_PADRAO_KWH[i+1]
                   for i in range(len(NIVEIS_BAT_PADRAO_KWH) - 1))


class TestOtimizacaoDiscreta:
    def test_status_ok(self, cens, meteo, p_eco):
        r = otimizar_discreto_sazonal(cens['A'], meteo, p_eco,
                                        horizonte_anos=15, bonus_PR_fv=1.07)
        assert r.status == "OK"
        assert r.tempo_solver_s < 30.0

    def test_capacidades_no_catalogo(self, cens, meteo, p_eco):
        """A capacidade escolhida deve ser EXATAMENTE um dos niveis."""
        r = otimizar_discreto_sazonal(cens['A'], meteo, p_eco,
                                        horizonte_anos=15, bonus_PR_fv=1.07)
        assert r.kWp_FV in NIVEIS_FV_PADRAO_KWP
        assert r.kWh_BAT in NIVEIS_BAT_PADRAO_KWH

    def test_capex_consistente_com_capacidade(self, cens, meteo, p_eco):
        """CAPEX deve refletir as capacidades selecionadas."""
        r = otimizar_discreto_sazonal(cens['B'], meteo, p_eco,
                                        horizonte_anos=15, bonus_PR_fv=1.07)
        # CAPEX > 0 se ha algum sistema selecionado
        if r.kWp_FV > 0 or r.kWh_BAT > 0:
            assert r.CAPEX_otimo_R > 0

    def test_niveis_customizados(self, cens, meteo, p_eco):
        """Permite passar niveis customizados."""
        niveis_fv = [0.0, 5.0, 10.0]
        niveis_bat = [0.0, 10.0, 20.0]
        r = otimizar_discreto_sazonal(
            cens['A'], meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07,
            niveis_FV_kWp=niveis_fv, niveis_BAT_kWh=niveis_bat)
        assert r.kWp_FV in niveis_fv
        assert r.kWh_BAT in niveis_bat

    def test_frac_renov_no_intervalo(self, cens, meteo, p_eco):
        r = otimizar_discreto_sazonal(cens['C'], meteo, p_eco,
                                        horizonte_anos=15, bonus_PR_fv=1.07)
        assert 0.0 <= r.fracao_renovavel_lp <= 1.0
