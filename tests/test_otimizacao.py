"""Testes do MILP sazonal — otimizacao.py."""
import numpy as np
import pytest

from cenarios import construir_cenarios
from exergoeconomia import ParametrosExergoEconomicos
from meteorologia import gerar_tmy_manaus
from otimizacao import (
    ALPHA_INCERTEZA_DEFAULT, CUSTO_PARTIDA_DIESEL_R,
    HORAS_MIN_DIESEL_SE_USADO, IDX_MILP, LOAD_FRAC_DIESEL_MIN,
    N_PARTIDAS_ANO_SE_USADO, N_VAR_MILP, SEASON_NAMES, SEASONS,
    _computar_coeficientes, _construir_milp, otimizar_cenario,
    pareto_c_ex_co2, pareto_capex_co2, preco_diesel_efetivo_R_L,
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


# ─── preco_diesel_efetivo_R_L ────────────────────────────────────────────
class TestPrecoDieselEfetivo:
    def test_horizonte_1_sem_escalacao(self):
        """Horizonte 1 com escalacao 0 -> preco inicial."""
        assert preco_diesel_efetivo_R_L(10.0, 0.0, 0.07, 1) == pytest.approx(10.0)

    def test_horizonte_n_sem_escalacao(self):
        """Sem escalacao, preco efetivo = preco inicial (independe do horizonte)."""
        for h in [5, 10, 15, 25]:
            assert preco_diesel_efetivo_R_L(10.0, 0.0, 0.07, h) == pytest.approx(10.0)

    def test_horizonte_zero_fallback(self):
        """Horizonte 0 -> retorna preco_inicial (fallback de divisao por zero)."""
        assert preco_diesel_efetivo_R_L(10.0, 0.02, 0.07, 0) == pytest.approx(10.0)

    def test_escalacao_aumenta_preco_efetivo(self):
        """Com escalacao positiva, preco efetivo > preco inicial."""
        p_inicial = 10.0
        p_efetivo = preco_diesel_efetivo_R_L(p_inicial, 0.02, 0.074, 15)
        assert p_efetivo > p_inicial

    def test_desconto_alto_aproxima_de_inicial(self):
        """Taxa de desconto muito alta minimiza pesos dos anos futuros."""
        p_baixo = preco_diesel_efetivo_R_L(10.0, 0.02, 0.074, 15)
        p_alto = preco_diesel_efetivo_R_L(10.0, 0.02, 0.50, 15)
        assert abs(p_alto - 10.0) < abs(p_baixo - 10.0)


# ─── _computar_coeficientes ──────────────────────────────────────────────
class TestComputarCoeficientes:
    def test_decomposicao_sazonal_soma_anual(self, cens, meteo):
        """A soma das estacoes deve ser igual ao total anual."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        # Demanda
        soma_E_carga = sum(coef.E_carga_por_estacao.values())
        assert soma_E_carga == pytest.approx(coef.E_carga_kWh, rel=1e-4)
        # Yield FV
        soma_Y_fv = sum(coef.yield_fv_por_estacao.values())
        assert soma_Y_fv == pytest.approx(coef.yield_fv_kWh_kWp, rel=1e-4)
        # Yield eolica
        soma_Y_eol = sum(coef.yield_eol_por_estacao.values())
        assert soma_Y_eol == pytest.approx(coef.yield_eol_kWh_kW, rel=1e-4)

    def test_fracao_ano_soma_um(self, cens, meteo):
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        assert sum(coef.fracao_ano_por_estacao.values()) == pytest.approx(1.0, abs=1e-3)

    def test_yield_fv_estacao_seca_maior_que_umida(self, cens, meteo):
        """Manaus: estacao seca tem ~16% mais sol."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        Y_seca = coef.yield_fv_por_estacao['seca']
        Y_umida = coef.yield_fv_por_estacao['umida']
        assert Y_seca > Y_umida * 1.1  # pelo menos 10% maior


# ─── _construir_milp ─────────────────────────────────────────────────────
class TestConstruirMilp:
    def test_dimensoes_corretas_sem_r9(self, cens, meteo, p_eco):
        """Com alpha_incerteza=0, MILP tem 15 restricoes (sem R9)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        c, A_ub, b_ub, lb, ub, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=0.0)
        assert len(c) == N_VAR_MILP == 17
        # 12 sazonais (6/est x 2) + 1 R5 anual + 2 binario = 15
        assert A_ub.shape == (15, 17)
        assert len(lb) == 17
        assert len(ub) == 17

    def test_dimensoes_corretas_com_r9(self, cens, meteo, p_eco):
        """Com alpha_incerteza > 0, MILP tem 16 restricoes (R9 ativa)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        c, A_ub, b_ub, lb, ub, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0,
            alpha_incerteza=ALPHA_INCERTEZA_DEFAULT)
        assert A_ub.shape == (16, 17)

    def test_bounds_validos(self, cens, meteo, p_eco):
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        c, A_ub, b_ub, lb, ub, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0)
        assert (lb >= 0).all()
        assert (ub >= lb).all()
        assert ub[IDX_MILP['y_dsl']] == 1.0

    def test_objetivo_nao_negativo(self, cens, meteo, p_eco):
        """Coeficientes de custo devem ser >= 0 (minimizacao)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        c, _, _, _, _, anuidade = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0)
        assert (c >= 0).all()
        assert anuidade > 0  # diesel CAPEX fixo > 0

    def test_custo_partida_diesel_no_objetivo(self, cens, meteo, p_eco):
        """O coeficiente de y_dsl deve incluir custo de partidas anuais."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        c, _, _, _, _, _ = _construir_milp(coef, p_eco, 15, 742.3, 10.0, 1.0)
        custo_y = c[IDX_MILP['y_dsl']]
        esperado = CUSTO_PARTIDA_DIESEL_R * N_PARTIDAS_ANO_SE_USADO
        assert custo_y == pytest.approx(esperado, rel=1e-6)


# ─── otimizar_cenario (integracao) ───────────────────────────────────────
class TestOtimizarCenario:
    def test_status_ok_3_cenarios(self, cens, meteo, p_eco):
        for cod in ['A', 'B', 'C']:
            o = otimizar_cenario(cens[cod], meteo, p_eco, horizonte_anos=15,
                                 bonus_PR_fv=1.07)
            assert o.status == 'OK', f"Cenario {cod} falhou: {o.status}"

    def test_dimensionamento_positivo(self, cens, meteo, p_eco):
        """Pelo menos UMA capacidade renovavel deve ser positiva.

        Com alpha_incerteza > 0 (default), o MILP pode optar por
        kWh_BAT=0 e usar diesel obrigatorio + HID para cobrir a noite.
        Esse e um otimo valido. O teste so garante que alguma renovavel
        foi instalada.
        """
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07)
        assert o.kWp_FV > 0 or o.kWh_BAT > 0 or o.kW_HID > 0
        # Demanda anual deve ser atendida (R6)
        assert o.kWp_FV > 0  # FV sempre faz sentido em Manaus

    def test_y_dsl_binario(self, cens, meteo, p_eco):
        """y_dsl deve ser exatamente 0 ou 1."""
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07)
        y = o.detalhe_obj_R['y_dsl_binario']
        assert y in [0, 1]

    def test_balanco_energetico(self, cens, meteo, p_eco):
        """E_fv_dir + E_eol + E_hid + E_bat_s + E_dsl >= E_carga (R6)."""
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07)
        coef = _computar_coeficientes(cens['A'], meteo, 218.4, bonus_PR_fv=1.07)
        suprimento = (o.E_fv_direto_kWh + o.E_eol_util_kWh + o.E_hid_util_kWh
                      + o.E_bat_saida_kWh + o.E_diesel_kWh)
        assert suprimento >= coef.E_carga_kWh - 1.0  # tolerancia 1 kWh

    def test_capex_positivo(self, cens, meteo, p_eco):
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07)
        assert o.CAPEX_otimo_R > 0

    def test_capex_inclui_fator_amazonia(self, cens, meteo, p_eco):
        """No modo_rio_negro o CAPEX deve refletir o fator 1.15 + estrutura flutuante."""
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07)
        # Reproduz o calculo manualmente com CAPEX efetivo
        cap_esp = (o.kWp_FV * 1000.0 * p_eco.capex_fv_R_Wp_efetivo
                   + o.kWh_BAT * p_eco.capex_bateria_R_kWh_efetivo
                   + o.kW_EOL * p_eco.capex_eolica_R_kW_efetivo)
        # CAPEX inclui tambem diesel; mas a soma dos componentes acima deve
        # ser <= CAPEX_total
        assert o.CAPEX_otimo_R >= cap_esp - 1e-6

    def test_deprecation_warning_max_iter_bsfc(self, cens, meteo, p_eco):
        """Argumentos deprecated devem emitir DeprecationWarning."""
        with pytest.warns(DeprecationWarning, match='max_iter_bsfc'):
            otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07, max_iter_bsfc=3)


# ─── Constantes globais ──────────────────────────────────────────────────
class TestConstantes:
    def test_seasons_cobrem_todos_os_meses(self):
        meses_total = []
        for meses in SEASONS.values():
            meses_total.extend(meses)
        assert sorted(meses_total) == list(range(1, 13))

    def test_load_frac_min_consistente_com_diesel(self):
        """LOAD_FRAC_DIESEL_MIN deve ser igual ao pot_minima_frac do gerador."""
        from fontes_renovaveis import ModeloGeradorDiesel
        ger = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=218.4)
        assert LOAD_FRAC_DIESEL_MIN == ger.pot_minima_frac

    def test_idx_milp_tem_todas_as_chaves_esperadas(self):
        for var in ['x_FV', 'x_BAT', 'x_EOL', 'y_dsl']:
            assert var in IDX_MILP
        for s in SEASON_NAMES:
            for prefix in ['E_fv_dir', 'E_fv_bat', 'E_eol', 'E_bat_s', 'E_dsl']:
                assert f"{prefix}_{s}" in IDX_MILP


# ─── Pareto ──────────────────────────────────────────────────────────────
class TestParetoCexCO2:
    def test_pareto_retorna_dataframe(self, cens, meteo, p_eco):
        df = pareto_c_ex_co2(cens['A'], meteo, p_eco, n_pontos=5,
                              bonus_PR_fv=1.07)
        assert len(df) == 5
        for col in ['co2_limite_ton_ano', 'co2_realizado_ton_ano',
                    'kWp_FV', 'c_ex_R_kWh']:
            assert col in df.columns

    def test_pareto_co2_realizado_respeita_limite(self, cens, meteo, p_eco):
        """CO2 realizado deve ser <= limite (tolerancia numerica)."""
        df = pareto_c_ex_co2(cens['A'], meteo, p_eco, n_pontos=5,
                              bonus_PR_fv=1.07)
        df_ok = df[df['status'] == 'OK']
        for _, row in df_ok.iterrows():
            assert row['co2_realizado_ton_ano'] <= row['co2_limite_ton_ano'] + 1e-3


class TestParetoCapexCO2:
    def test_pareto_capex_dataframe(self, cens, meteo, p_eco):
        df = pareto_capex_co2(cens['A'], meteo, p_eco, n_pontos=5,
                              bonus_PR_fv=1.07)
        assert len(df) == 5

    def test_pareto_capex_co2_monotonico_decrescente(self, cens, meteo, p_eco):
        """Conforme CAPEX aumenta, CO2 deve diminuir (ate saturar em zero)."""
        df = pareto_capex_co2(cens['A'], meteo, p_eco, n_pontos=8,
                              bonus_PR_fv=1.07)
        df_ok = df[df['status'] == 'OK'].sort_values('capex_limite_R')
        co2 = df_ok['co2_realizado_ton_ano'].values
        # Cada ponto deve ter CO2 <= ponto anterior (tolerancia numerica)
        for i in range(len(co2) - 1):
            assert co2[i+1] <= co2[i] + 1e-3

    def test_capex_baixo_implica_diesel(self, cens, meteo, p_eco):
        """Com CAPEX muito baixo, sistema deve usar mais diesel."""
        df = pareto_capex_co2(cens['A'], meteo, p_eco, n_pontos=4,
                              bonus_PR_fv=1.07)
        df_ok = df[df['status'] == 'OK'].sort_values('capex_limite_R')
        # Primeiro ponto: CAPEX minimo -> deve ter diesel
        assert df_ok['E_diesel_kWh'].iloc[0] > 0
        # Ultimo ponto: CAPEX maximo -> deve ter zero ou pouco diesel
        assert df_ok['E_diesel_kWh'].iloc[-1] <= df_ok['E_diesel_kWh'].iloc[0]


# --- Indice de incerteza (R9 - backup mandatorio) ---
class TestIndiceIncerteza:
    """Testa a restricao R9 (item 7) que forca o motor a cobrir uma fracao
    minima da demanda como reserva contra incerteza climatica/de demanda.
    """

    def test_alpha_zero_omite_R9(self, cens, meteo, p_eco):
        """Com alpha=0, R9 nao e adicionada (compatibilidade legada)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        _, A_ub, _, _, _, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=0.0)
        assert A_ub.shape[0] == 15  # sem R9

    def test_alpha_positivo_adiciona_R9(self, cens, meteo, p_eco):
        """Com alpha>0, R9 e adicionada (16a restricao)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        _, A_ub, _, _, _, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=0.10)
        assert A_ub.shape[0] == 16

    def test_alpha_zero_y_dsl_livre(self, cens, meteo, p_eco):
        """Com alpha=0, lb[y_dsl]=0 (binario pode ser zero)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        _, _, _, lb, ub, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=0.0)
        assert lb[IDX_MILP['y_dsl']] == 0.0
        assert ub[IDX_MILP['y_dsl']] == 1.0

    def test_alpha_positivo_forca_y_dsl_1(self, cens, meteo, p_eco):
        """Com alpha>0, lb[y_dsl]=1 (motor obrigatorio)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        _, _, _, lb, ub, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=0.10)
        assert lb[IDX_MILP['y_dsl']] == 1.0
        assert ub[IDX_MILP['y_dsl']] == 1.0

    def test_R9_coeficientes_corretos(self, cens, meteo, p_eco):
        """R9: -sum_s E_dsl_s <= -alpha * E_carga_anual.

        Verifica que a ultima linha de A_ub tem -1.0 nos indices E_dsl_s
        e que b_ub corresponde a -alpha * E_carga_anual.
        """
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        alpha = 0.125
        _, A_ub, b_ub, _, _, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=alpha)
        linha_r9 = A_ub[-1]
        for s in SEASON_NAMES:
            assert linha_r9[IDX_MILP[f'E_dsl_{s}']] == -1.0
        E_carga_anual = sum(coef.E_carga_por_estacao[s] for s in SEASON_NAMES)
        assert b_ub[-1] == pytest.approx(-alpha * E_carga_anual, rel=1e-6)

    def test_alpha_default_cobre_demanda_minima(self, cens, meteo, p_eco):
        """Com alpha=ALPHA_INCERTEZA_DEFAULT, E_diesel >= alpha * E_carga."""
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07,
                             alpha_incerteza=ALPHA_INCERTEZA_DEFAULT)
        assert o.status == 'OK'
        coef = _computar_coeficientes(cens['A'], meteo, 218.4, bonus_PR_fv=1.07)
        E_carga_anual = coef.E_carga_kWh
        assert o.E_diesel_kWh >= ALPHA_INCERTEZA_DEFAULT * E_carga_anual - 1.0

    def test_alpha_default_y_dsl_eh_1(self, cens, meteo, p_eco):
        """Com alpha default, y_dsl deve ser exatamente 1 nos 3 cenarios."""
        for cod in ['A', 'B', 'C']:
            o = otimizar_cenario(cens[cod], meteo, p_eco, horizonte_anos=15,
                                 bonus_PR_fv=1.07,
                                 alpha_incerteza=ALPHA_INCERTEZA_DEFAULT)
            assert o.detalhe_obj_R['y_dsl_binario'] == 1, (
                f"Cenario {cod}: y_dsl={o.detalhe_obj_R['y_dsl_binario']}")

    def test_alpha_zero_pode_zerar_diesel(self, cens, meteo, p_eco):
        """Sem indice de incerteza, o LP pode rejeitar o diesel (y_dsl=0)."""
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07, alpha_incerteza=0.0)
        assert o.status == 'OK'
        assert o.E_diesel_kWh >= 0

    def test_alpha_aumenta_E_diesel_monotonicamente(self, cens, meteo, p_eco):
        """Aumentar alpha deve nao reduzir E_diesel."""
        E_dsl_anteriores = []
        for alpha in [0.0, 0.10, 0.20]:
            o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                                 bonus_PR_fv=1.07, alpha_incerteza=alpha)
            assert o.status == 'OK'
            E_dsl_anteriores.append(o.E_diesel_kWh)
        assert E_dsl_anteriores[1] >= E_dsl_anteriores[0] - 1.0
        assert E_dsl_anteriores[2] >= E_dsl_anteriores[1] - 1.0

    def test_alpha_alto_pode_dominar_R8(self, cens, meteo, p_eco):
        """Com alpha alto (ex.: 30%), R9 deve dominar a carga minima R8."""
        alpha = 0.30
        o = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                             bonus_PR_fv=1.07, alpha_incerteza=alpha)
        assert o.status == 'OK'
        coef = _computar_coeficientes(cens['A'], meteo, 218.4, bonus_PR_fv=1.07)
        assert o.E_diesel_kWh >= alpha * coef.E_carga_kWh - 1.0

    def test_alpha_negativo_nao_aplica_R9(self, cens, meteo, p_eco):
        """alpha <= 0 deve omitir R9 (mesmo que negativo)."""
        coef = _computar_coeficientes(cens['A'], meteo, 218.4)
        _, A_ub, _, lb, _, _ = _construir_milp(
            coef, p_eco, 15, 742.3, 10.0, 1.0, alpha_incerteza=-0.05)
        assert A_ub.shape[0] == 15
        assert lb[IDX_MILP['y_dsl']] == 0.0
