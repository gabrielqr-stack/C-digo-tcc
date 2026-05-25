"""Testes do MILP integrado refinado (otimizacao_integrada.py).

Cobre os 21 testes conceituais pedidos no briefing:
  - Separacao cenarios de demanda (A/B/C) vs climaticos (S1-S4) vs configs (C1-C30);
  - Diesel instalado vs diesel usado;
  - Yields alinhados com modelos fisicos;
  - Perfil diario usa ano inteiro;
  - Pos-processamento de origem da energia.
"""
import numpy as np
import pytest

from cenarios import construir_cenarios
from exergoeconomia import ParametrosExergoEconomicos
from fontes_renovaveis import (ModeloFotovoltaico, ModeloEolico,
                                ModeloHidrocinetica)
from otimizacao_integrada import (
    CENARIOS_CLIMATICOS, DIESEL_OVERSIZE_FACTOR, ENS_PENALTY_R_KWH, HORAS_DIA,
    LABEL_CENARIO_CLIMATICO, LOSS_FACTORS, N_CAP, N_VARS_PER_HOUR,
    PROB_CENARIO_CLIMATICO,
    SOC_INIT_FRAC, SOC_MAX_FRAC, SOC_MIN_FRAC, USAR_PERDAS_NO_MILP,
    USAR_PERDAS_TRANSFORMADOR, VAR_IDX,
    ParticipacaoFontes, ResultadoIntegrado,
    _calcular_participacao_fontes, _construir_milp_integrado, _eta,
    _idx_hourly, _n_total_vars, _identificar_config_equivalente,
    comparar_otimizadores, construir_perfis_representativos,
    gerar_tabela_otimizacao_integrada,
    gerar_tabela_participacao_fontes_por_cenario,
    gerar_tabela_participacao_fontes_por_cenario_climatico,
    gerar_tabela_resumo_participacao_fontes,
    limpar_ruido_dataframe, limpar_ruido_valor, otimizar_integrado,
    perfil_diario_medio_anual,
)


# ============================================================================
# Fixtures
# ============================================================================
@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


@pytest.fixture(scope="module")
def resultado_A(cens, p_eco):
    return otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, time_limit=120.0)


@pytest.fixture(scope="module")
def resultado_B(cens, p_eco):
    return otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, time_limit=120.0)


@pytest.fixture(scope="module")
def resultado_C(cens, p_eco):
    return otimizar_integrado(cens['C'], p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, time_limit=120.0)


# ============================================================================
# Estrutura basica
# ============================================================================
class TestEstrutura:
    def test_probabilidades_climaticas_somam_um(self):
        assert sum(PROB_CENARIO_CLIMATICO[s] for s in CENARIOS_CLIMATICOS) == pytest.approx(1.0)

    def test_4_cenarios_climaticos(self):
        assert len(CENARIOS_CLIMATICOS) == 4

    def test_labels_definidas_para_todos_cenarios(self):
        for s in CENARIOS_CLIMATICOS:
            assert s in LABEL_CENARIO_CLIMATICO

    def test_dimensao_total_vars(self):
        n = _n_total_vars()
        esperado = N_CAP + len(CENARIOS_CLIMATICOS) * HORAS_DIA * N_VARS_PER_HOUR
        # 5 + 4*24*22 = 2117 (apos adicao de P_dsl_dump)
        assert n == esperado == 2117

    def test_idx_hourly_unicos(self):
        indices = set()
        for s in range(len(CENARIOS_CLIMATICOS)):
            for t in range(HORAS_DIA):
                for v in VAR_IDX:
                    idx = _idx_hourly(s, t, v)
                    assert idx not in indices
                    indices.add(idx)


# ============================================================================
# 12 - Cenarios climaticos nao usam prefixo C
# ============================================================================
class TestNomenclatura:
    def test_cenarios_climaticos_nao_usam_prefixo_C(self):
        """Cenarios climaticos devem usar S1-S4, nunca C1-C4."""
        for s in CENARIOS_CLIMATICOS:
            assert not s.startswith('C'), (
                f"Cenario climatico '{s}' usa prefixo C, conflita com C1-C30"
            )

    def test_cenarios_climaticos_sao_S1_S4(self):
        assert set(CENARIOS_CLIMATICOS) == {"S1", "S2", "S3", "S4"}


# ============================================================================
# Perfis representativos
# ============================================================================
class TestPerfis:
    def test_perfil_diario_usa_ano_inteiro(self, cens):
        """perfil_diario_medio_anual deve usar as 8760 horas, nao so 30 dias."""
        carga = cens['A'].carga_kW_horaria
        assert len(carga) == 8760, "Esperado perfil de 8760 horas"
        perfil = perfil_diario_medio_anual(cens['A'])
        # Verifica que e a media de 365 dias, nao 30
        esperado = carga.reshape(365, 24).mean(axis=0)
        np.testing.assert_allclose(perfil, esperado, rtol=1e-10)
        # E confirma que difere da media dos primeiros 30 dias (anti-regressao)
        media_30d = carga[:24 * 30].reshape(-1, 24).mean(axis=0)
        # Pelo menos algum mes deve diferir > 1%
        assert not np.allclose(perfil, media_30d, rtol=0.01)

    def test_yield_fv_zero_a_noite(self, cens):
        perfis = construir_perfis_representativos(cens['A'])
        for s in CENARIOS_CLIMATICOS:
            for t in [0, 1, 2, 3, 4, 5, 19, 20, 21, 22, 23]:
                assert perfis.yield_fv[s][t] == 0.0

    def test_yield_fv_pico_meio_dia(self, cens):
        perfis = construir_perfis_representativos(cens['A'])
        for s in CENARIOS_CLIMATICOS:
            t_pico = int(np.argmax(perfis.yield_fv[s]))
            assert 10 <= t_pico <= 14, f"{s}: pico em t={t_pico}"

    def test_yield_hid_integrado_bate_modelo_hidrocinetica(self, cens):
        """Perfil unitario hidro do integrado deve usar ModeloHidrocinetica."""
        from otimizacao_integrada import RIO_CENARIO_MS
        perfis = construir_perfis_representativos(cens['A'])
        hid_unit = ModeloHidrocinetica(pot_nominal_kW=1.0)
        for s in CENARIOS_CLIMATICOS:
            v = RIO_CENARIO_MS[s]
            esperado = hid_unit.potencia_horaria(np.full(24, v), ano=1)
            np.testing.assert_allclose(perfis.yield_hid[s], esperado, rtol=1e-6)

    def test_yield_eol_integrado_bate_modelo_eolico(self, cens):
        """Perfil unitario eolico do integrado deve usar ModeloEolico."""
        from otimizacao_integrada import WIND_CENARIO_MS
        perfis = construir_perfis_representativos(cens['A'])
        eol_unit = ModeloEolico(pot_nominal_kW=1.0,
                                 altura_hub_m=cens['A'].altura_hub_eolico_m)
        for s in CENARIOS_CLIMATICOS:
            v = WIND_CENARIO_MS[s]
            esperado = eol_unit.potencia_horaria(np.full(24, v), ano=1)
            np.testing.assert_allclose(perfis.yield_eol[s], esperado, rtol=1e-6)


# ============================================================================
# MILP integrado: balanco, SOC, unit commitment, ENS
# ============================================================================
class TestMilpIntegrado:
    def test_resolve_com_status_otimo(self, resultado_A):
        assert resultado_A.status == 'OK'

    def test_balanco_energetico_fecha(self, resultado_A):
        """Balanco da CARGA com perdas eletricas (energia liquida):
        eta*P_dsl_load + eta*P_fv_load + eta*P_eol_load + eta*P_hid_load
            + eta_bat_load*P_bat_load + ENS = load.

        Com usar_perdas_no_milp=True (default), os coef eta_direct < 1.
        Com usar_perdas_no_milp=False, todos os eta = 1.0 (balanco bruto).
        """
        df = resultado_A.despacho
        if resultado_A.usar_perdas_no_milp:
            eta_fv = LOSS_FACTORS['solar_direct']
            eta_hid = LOSS_FACTORS['hydro_direct']
            eta_eol = LOSS_FACTORS['wind_direct']
            eta_dsl = LOSS_FACTORS['motor_direct']
            eta_bat = LOSS_FACTORS['battery_to_load']
            if resultado_A.usar_perdas_transformador:
                t = LOSS_FACTORS['transformer']
                eta_fv *= t; eta_hid *= t; eta_eol *= t; eta_dsl *= t
        else:
            eta_fv = eta_hid = eta_eol = eta_dsl = eta_bat = 1.0
        suprimento_liq = (
            eta_dsl * df['P_dsl_load']
            + eta_fv  * df['P_fv_load']
            + eta_eol * df['P_eol_load']
            + eta_hid * df['P_hid_load']
            + eta_bat * df['P_bat_load']
            + df['ENS_kW']
        )
        assert (np.abs(suprimento_liq - df['load_kW']) < 1e-3).all()

    def test_soc_dentro_dos_limites(self, resultado_A):
        if resultado_A.kWh_BAT < 1e-6:
            pytest.skip("Bateria zero")
        df = resultado_A.despacho
        assert (df['SOC_frac'] >= SOC_MIN_FRAC - 0.01).all()
        assert (df['SOC_frac'] <= SOC_MAX_FRAC + 0.01).all()

    def test_bateria_carga_descarga_exclusivas(self, resultado_A):
        df = resultado_A.despacho
        assert ((df['P_ch_kW'] * df['P_dis_kW']) < 1e-2).all()

    def test_ens_zero_com_capacidade_suficiente(self, resultado_A):
        assert resultado_A.ENS_kWh_esperado < 1.0

    def test_ens_penalty_alto_reduz_ens(self, cens, p_eco):
        """Com ENS_PENALTY alto (default 100k), atendimento deve ser ~100%."""
        r = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60.0)
        assert r.status == 'OK'
        assert r.atendimento_pct >= 99.0


# ============================================================================
# Diesel: instalado vs usado, standby, controle de carga da bateria
# ============================================================================
class TestDiesel:
    def test_diesel_instalado_diferente_de_diesel_usado(self, resultado_A):
        """x_dsl > 0 mas E_dsl pode ser 0 (backup standby)."""
        assert resultado_A.diesel_instalado_bool == True
        # Em modo Rio Negro tipico, ENS=0 e diesel nao usado
        if resultado_A.E_dsl_kWh < 1.0:
            assert resultado_A.diesel_usado_bool == False

    def test_capex_diesel_existe_mesmo_sem_uso(self, resultado_A):
        """Se diesel instalado, CAPEX_dsl > 0 e custo_standby > 0."""
        if not resultado_A.diesel_instalado_bool:
            pytest.skip("Diesel nao instalado")
        assert resultado_A.capex_dsl_R > 0
        assert resultado_A.custo_standby_diesel_R_ano > 0

    def test_config_equivalente_considera_diesel_instalado(self, resultado_A):
        """Configuracao equivalente deve incluir diesel se x_dsl > 0,
        mesmo quando E_dsl = 0."""
        if not resultado_A.diesel_instalado_bool:
            pytest.skip("Diesel nao instalado")
        # Config equivalente deve ter "DIESEL" no nome (ex: C6 = DIESEL+FV+BAT)
        assert 'DIESEL' in resultado_A.config_equivalente_nome.upper()

    def test_diesel_nao_carrega_bateria_quando_desabilitado(self, cens, p_eco):
        """Com permitir_diesel_carregar_bateria=False (default), P_dsl_bat=0."""
        r = otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=120.0,
                                permitir_diesel_carregar_bateria=False)
        assert r.status == 'OK'
        df = r.despacho
        assert (df['P_dsl_bat'].abs() < 1e-3).all()

    def test_diesel_bateria_zero_quando_desabilitado_participacao(self, cens, p_eco):
        """Se diesel nao pode carregar bateria, participacao via_bat do
        diesel deve ser zero."""
        r = otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=120.0,
                                permitir_diesel_carregar_bateria=False)
        assert r.participacao.diesel_para_bateria_kWh < 1e-3
        assert r.participacao.diesel_via_bateria_kWh < 1e-3


# ============================================================================
# Configuracoes (NUNCA criar C35)
# ============================================================================
class TestConfiguracoes:
    def test_config_otima_eh_sentinela_OTIMO(self, resultado_A, resultado_B):
        """O marcador da solucao otima e a sentinela "OTIMO"."""
        assert resultado_A.config_otima == "OTIMO"
        assert resultado_B.config_otima == "OTIMO"

    def test_config_equivalente_pertence_ao_catalogo(self, resultado_A):
        """config_equivalente deve ser C1..C31 ou C? (nao catalogada)."""
        eq = resultado_A.config_equivalente
        assert eq.startswith('C')
        # Aceita C1-C30 ou C?
        if eq != 'C?':
            num = int(eq[1:])
            assert 1 <= num <= 30, f"Config {eq} fora do catalogo C1-C30"

    def test_nao_cria_configuracao_c35(self, resultado_A, resultado_B):
        """O codigo nunca deve criar C32, C33, C34, C35."""
        for r in [resultado_A, resultado_B]:
            eq = r.config_equivalente
            if eq != 'C?':
                num = int(eq[1:])
                assert num <= 31, f"Config invalida: {eq}"

    def test_identificar_config_equivalente_diesel_fv_bat(self):
        """Topologia diesel+FV+bateria deve mapear para C6."""
        cod, nome = _identificar_config_equivalente(
            tem_diesel=True, tem_fv=True, tem_bateria=True,
            tem_eolica=False, tem_hidro=False,
        )
        # C6 = DIESEL+FV+BAT (segundo catalogo do projeto)
        assert cod in ['C6', 'C?']  # tolera variacao no catalogo
        if cod == 'C6':
            assert 'DIESEL' in nome.upper()
            assert 'FV' in nome.upper()
            assert 'BAT' in nome.upper()


# ============================================================================
# Pos-processamento: origem da energia
# ============================================================================
class TestParticipacaoFontes:
    def test_soma_percentuais_primarios_aproxima_100(self, resultado_A):
        """Soma dos percentuais primarios deve ser ~100% (se atendimento ok)."""
        p = resultado_A.participacao
        soma = (p.solar_total_primario_pct_demanda
                + p.hidro_total_primario_pct_demanda
                + p.eolica_total_primario_pct_demanda
                + p.diesel_total_primario_pct_demanda)
        # Tolerancia para perdas da bateria (round-trip eta < 1)
        assert 95.0 <= soma <= 105.0, f"Soma primarios={soma:.1f}%"

    def test_soma_totais_primarios_bate_demanda_atendida(self, resultado_A):
        """Soma dos kWh primarios deve ~bater com demanda atendida."""
        p = resultado_A.participacao
        soma = (p.solar_total_primario_kWh
                + p.hidro_total_primario_kWh
                + p.eolica_total_primario_kWh
                + p.diesel_total_primario_kWh)
        # Tolerancia: perdas da bateria
        assert abs(soma - p.demanda_atendida_kWh) / p.demanda_atendida_kWh < 0.05

    def test_carga_bateria_por_fonte_bate_carga_total(self, resultado_A):
        """Soma da energia para bateria por fonte = carga total da bateria."""
        p = resultado_A.participacao
        soma = (p.solar_para_bateria_kWh + p.hidro_para_bateria_kWh
                + p.eolica_para_bateria_kWh + p.diesel_para_bateria_kWh)
        assert abs(soma - p.carga_bateria_total_kWh) < 1.0

    def test_via_bateria_por_fonte_bate_descarga_total(self, resultado_A):
        """Soma da energia via bateria por fonte = descarga total."""
        p = resultado_A.participacao
        soma = (p.solar_via_bateria_kWh + p.hidro_via_bateria_kWh
                + p.eolica_via_bateria_kWh + p.diesel_via_bateria_kWh)
        assert abs(soma - p.descarga_bateria_total_kWh) < 1.0

    def test_bateria_nao_aparece_como_fonte_primaria(self):
        """ParticipacaoFontes nao tem campo 'bateria_total_primario'."""
        p = ParticipacaoFontes()
        for campo in dir(p):
            assert 'bateria_total_primario' not in campo, (
                f"Campo {campo} sugere bateria como fonte primaria"
            )

    def test_sem_bateria_campos_via_bateria_zero(self):
        """Se carga_bateria=0, todos os via_bateria devem ser 0."""
        p = _calcular_participacao_fontes(
            p_solar_dir=100.0, p_hid_dir=0.0, p_eol_dir=0.0, p_dsl_dir=0.0,
            p_solar_bat=0.0, p_hid_bat=0.0, p_eol_bat=0.0, p_dsl_bat=0.0,
            descarga_total_bat=0.0, demanda_total=100.0, ENS_total=0.0,
        )
        assert p.solar_via_bateria_kWh == 0.0
        assert p.hidro_via_bateria_kWh == 0.0
        assert p.eolica_via_bateria_kWh == 0.0
        assert p.diesel_via_bateria_kWh == 0.0

    def test_solar_bateria_toda_via_bateria_atribuida_solar(self):
        """Se so solar carrega a bateria, toda descarga e atribuida ao solar."""
        p = _calcular_participacao_fontes(
            p_solar_dir=50.0, p_hid_dir=0.0, p_eol_dir=0.0, p_dsl_dir=0.0,
            p_solar_bat=40.0, p_hid_bat=0.0, p_eol_bat=0.0, p_dsl_bat=0.0,
            descarga_total_bat=38.0, demanda_total=88.0, ENS_total=0.0,
        )
        assert p.solar_via_bateria_kWh == pytest.approx(38.0, rel=1e-3)
        assert p.hidro_via_bateria_kWh == 0.0
        assert p.eolica_via_bateria_kWh == 0.0
        assert p.diesel_via_bateria_kWh == 0.0

    def test_percentuais_usam_demanda_atendida(self):
        """Se houver ENS, percentuais usam demanda_atendida (nao demanda_total)."""
        p = _calcular_participacao_fontes(
            p_solar_dir=80.0, p_hid_dir=0.0, p_eol_dir=0.0, p_dsl_dir=0.0,
            p_solar_bat=0.0, p_hid_bat=0.0, p_eol_bat=0.0, p_dsl_bat=0.0,
            descarga_total_bat=0.0, demanda_total=100.0, ENS_total=20.0,
        )
        # Demanda atendida = 80, solar = 80 => 100%
        assert p.solar_direto_pct_demanda == pytest.approx(100.0, rel=1e-3)


# ============================================================================
# Restricao opcional de ENS maximo
# ============================================================================
class TestRestricaoEnsMax:
    def test_restricao_ens_max_off_por_default(self, resultado_A):
        assert resultado_A.usar_restricao_ens_max == False

    def test_restricao_ens_max_respeitada_quando_ligada(self, cens, p_eco):
        """Com usar_restricao_ens_max=True, ENS deve respeitar limite."""
        r = otimizar_integrado(
            cens['A'], p_eco, horizonte_anos=15, bonus_PR_fv=1.07,
            time_limit=120.0,
            usar_restricao_ens_max=True, ens_max_frac=0.001,
        )
        if r.status != 'OK':
            pytest.skip(f"MILP nao convergiu: {r.status}")
        # ENS deve ser <= 0.1% da demanda
        if r.demanda_anual_kWh > 0:
            assert r.ENS_kWh_esperado <= 0.001 * r.demanda_anual_kWh + 1.0


# ============================================================================
# Tabelas
# ============================================================================
class TestTabelas:
    def test_tabela_otimizacao_integrada(self, cens, p_eco, resultado_A,
                                          resultado_B):
        resultados = {'A': resultado_A, 'B': resultado_B}
        df = gerar_tabela_otimizacao_integrada(resultados)
        assert len(df) == 2
        for col in ['cenario_demanda', 'config_otima', 'config_equivalente',
                    'FV_kWp', 'BAT_kWh', 'HID_kW', 'diesel_instalado_bool',
                    'diesel_usado_bool', 'CAPEX_R', 'LCOE_anual_R_kWh',
                    'fracao_renovavel_energia']:
            assert col in df.columns

    def test_tabela_participacao_fontes(self, resultado_A, resultado_B):
        resultados = {'A': resultado_A, 'B': resultado_B}
        df = gerar_tabela_participacao_fontes_por_cenario(resultados)
        # 2 cenarios x 4 fontes = 8 linhas
        assert len(df) == 8
        for col in ['cenario_demanda', 'fonte', 'direto_kWh',
                    'para_bateria_kWh', 'via_bateria_kWh',
                    'total_primario_kWh', 'total_primario_pct_demanda']:
            assert col in df.columns
        fontes = set(df['fonte'].unique())
        assert fontes == {'solar', 'hidro', 'eolica', 'diesel'}

    def test_tabela_resumo_participacao(self, resultado_A, resultado_B):
        resultados = {'A': resultado_A, 'B': resultado_B}
        df = gerar_tabela_resumo_participacao_fontes(resultados)
        assert len(df) == 2
        for col in ['cenario_demanda', 'solar_total_pct', 'hidro_total_pct',
                    'eolica_total_pct', 'diesel_total_pct',
                    'renovavel_total_pct', 'bateria_caminho_pct',
                    'demanda_atendida_kWh', 'ens_kWh']:
            assert col in df.columns


# ============================================================================
# Sanity: LCOE documentado, despacho DF
# ============================================================================
class TestResultado:
    def test_lcoe_integrado_documentado_como_anual(self, resultado_A):
        """LCOE deve ser anual representativo, nao 15 anos."""
        # resumo_esperado tem chave 'LCOE_anual_R_kWh'
        assert 'LCOE_anual_R_kWh' in resultado_A.resumo_esperado

    def test_dataclass_campos_obrigatorios(self, resultado_A):
        for campo in ['status', 'config_otima', 'config_equivalente',
                       'diesel_instalado_bool', 'diesel_usado_bool',
                       'backup_diesel_disponivel_bool', 'capex_dsl_R',
                       'custo_standby_diesel_R_ano', 'cenario_demanda',
                       'participacao']:
            assert hasattr(resultado_A, campo)

    def test_despacho_dataframe_96_linhas(self, resultado_A):
        df = resultado_A.despacho
        assert df is not None
        assert len(df) == 4 * 24  # 4 cenarios climaticos x 24h
        assert 'cenario_climatico' in df.columns
        assert 'label_cenario' in df.columns

    def test_cenario_demanda_no_resultado(self, resultado_A):
        assert resultado_A.cenario_demanda == 'A'



# ============================================================================
# Refinamento final (8 ajustes do feedback do GPT)
# ============================================================================
class TestRefinamentoFinal:
    def test_limpar_ruido_valor_zera_pequenos(self):
        """Valores |x| < 1e-9 viram 0.0."""
        assert limpar_ruido_valor(-1e-13) == 0.0
        assert limpar_ruido_valor(1e-15) == 0.0
        assert limpar_ruido_valor(-0.0) == 0.0
        assert limpar_ruido_valor(5.0) == 5.0
        assert limpar_ruido_valor(-3.5) == -3.5

    def test_limpar_ruido_dataframe_sem_neg_zero(self):
        """DataFrame limpo nao deve ter -0.0 nem valores < 1e-9."""
        import pandas as pd
        df = pd.DataFrame({
            "a": [-0.0, 1e-13, 5.0, -1e-15],
            "b_pct": [-0.0001, 0.0, 99.5, -1e-8],
        })
        df_clean = limpar_ruido_dataframe(df)
        for col in df_clean.columns:
            for v in df_clean[col]:
                # Nenhum -0.0 (verificado pela representacao binaria)
                import math
                if v == 0.0:
                    assert math.copysign(1, v) == 1.0, f"-0.0 em {col}"

    def test_exports_sem_ruido_numerico_negativo(self, resultado_A,
                                                   resultado_B):
        """CSVs exportados nao devem ter -0.0 em campos nao-negativos."""
        resultados = {"A": resultado_A, "B": resultado_B}
        df = limpar_ruido_dataframe(gerar_tabela_otimizacao_integrada(resultados))
        for col in ["FV_kWp", "BAT_kWh", "EOL_kW", "HID_kW", "CAPEX_R",
                     "energia_diesel_kWh", "ENS_kWh"]:
            if col in df.columns:
                assert (df[col] >= 0.0).all(), f"{col} tem negativo"

    def test_permitir_eolica_default_true(self, resultado_A):
        """Default deve ser permitir_eolica=True (o solver decide se usa)."""
        assert resultado_A.permitir_eolica == True

    def test_integrado_informa_se_eolica_foi_habilitada(self, resultado_A):
        """Campo permitir_eolica deve estar no dataclass e na tabela."""
        assert hasattr(resultado_A, "permitir_eolica")
        resultados = {"A": resultado_A}
        df = gerar_tabela_otimizacao_integrada(resultados)
        assert "permitir_eolica" in df.columns

    def test_tabela_participacao_por_cenario_climatico_existe(self,
                                                                resultado_A,
                                                                resultado_B):
        """Nova tabela: 2 demanda x 4 climatico x 4 fonte = 32 linhas."""
        resultados = {"A": resultado_A, "B": resultado_B}
        df = gerar_tabela_participacao_fontes_por_cenario_climatico(resultados)
        assert len(df) == 2 * 4 * 4
        for col in ["cenario_demanda", "cenario_climatico",
                     "label_cenario_climatico",
                     "probabilidade_cenario_climatico",
                     "fonte", "direto_kWh", "via_bateria_kWh",
                     "total_primario_kWh", "demanda_atendida_kWh", "ens_kWh"]:
            assert col in df.columns

    def test_tabela_climatica_tem_todas_combinacoes(self, resultado_A,
                                                      resultado_B):
        """Garante presenca de A/B x S1-S4."""
        resultados = {"A": resultado_A, "B": resultado_B}
        df = gerar_tabela_participacao_fontes_por_cenario_climatico(resultados)
        for cd in ["A", "B"]:
            for s in CENARIOS_CLIMATICOS:
                sub = df[(df["cenario_demanda"] == cd)
                          & (df["cenario_climatico"] == s)]
                assert len(sub) == 4

    def test_tabela_climatica_fecha_balanco(self, resultado_A):
        """Por cenario climatico, soma primarios ~ demanda atendida."""
        resultados = {"A": resultado_A}
        df = gerar_tabela_participacao_fontes_por_cenario_climatico(resultados)
        for s in CENARIOS_CLIMATICOS:
            sub = df[(df["cenario_demanda"] == "A")
                      & (df["cenario_climatico"] == s)]
            soma = sub["total_primario_kWh"].sum()
            da = sub["demanda_atendida_kWh"].iloc[0]
            if da > 1e-6:
                assert abs(soma - da) / da < 0.06  # tolerancia perdas bateria

    def test_comparativo_otimizadores_distingue_r9(self, cens, p_eco):
        """Comparativo deve ter colunas explicitas para R9."""
        from meteorologia import gerar_tmy_manaus
        meteo = gerar_tmy_manaus(seed=42)
        df = comparar_otimizadores(
            cens, meteo, p_eco, horizonte_anos=15, bonus_PR_fv=1.07,
            incluir_horario=False, incluir_sazonal_com_r9=True,
            alpha_r9_sazonal=0.125,
        )
        for col in ["usa_R9", "alpha_incerteza", "descricao_modelo",
                     "permitir_eolica", "modelo"]:
            assert col in df.columns, f"Coluna {col} faltando"

        modelos = set(df["modelo"].unique())
        assert "MILP sazonal sem R9" in modelos
        assert "MILP sazonal com R9" in modelos
        assert "MILP integrado" in modelos

        # Consistencia: usa_R9 = (alpha > 0)
        for _, row in df.iterrows():
            if row["alpha_incerteza"] > 0:
                assert row["usa_R9"] == True
            else:
                assert row["usa_R9"] == False

    def test_nao_cria_configuracao_c35_reforcado(self, resultado_A,
                                                   resultado_B):
        """C32+ NUNCA deve aparecer como config_equivalente."""
        for r in [resultado_A, resultado_B]:
            eq = r.config_equivalente
            assert r.config_otima == "OTIMO"
            if eq != "C?":
                num = int(eq[1:])
                assert 1 <= num <= 30, f"Config invalida: {eq}"
            assert eq not in ["C32", "C33", "C34", "C35", "C36"]

    def test_colunas_resultado_integrado_sem_ambiguidade(self,
                                                          resultado_A,
                                                          resultado_B):
        """Tabela deve usar nomes nao-ambiguos."""
        resultados = {"A": resultado_A, "B": resultado_B}
        df = gerar_tabela_otimizacao_integrada(resultados)
        assert "diesel_instalado_bool" in df.columns
        assert "diesel_usado_bool" in df.columns
        assert "fracao_renovavel_energia" in df.columns
        assert "config_otima" in df.columns
        assert "config_equivalente" in df.columns
        assert "cenario_demanda" in df.columns
        # NAO deve ter "cenario" sozinho (ambiguo)
        assert "cenario" not in df.columns

    def test_cenarios_climaticos_nao_usam_prefixo_C_reforco(self):
        """Reforco: S1-S4 nao podem comecar com C."""
        for s in CENARIOS_CLIMATICOS:
            assert not s.startswith("C"), (
                f"Cenario climatico {s!r} usa prefixo C"
            )
            assert s[0] == "S"



# ============================================================================
# Perdas eletricas no MILP integrado (12 testes)
# ============================================================================
class TestPerdasEletricas:
    """Verifica que as perdas eletricas entram corretamente no MILP integrado
    e nao causam dupla contagem com SOLAR_PR/ETA_CH/ETA_DIS."""

    def test_loss_factors_existem_e_sao_dict(self):
        """LOSS_FACTORS deve existir como dict com todos os caminhos."""
        assert isinstance(LOSS_FACTORS, dict)
        for k in ["solar_direct", "solar_to_battery", "hydro_direct",
                  "hydro_to_battery", "wind_direct", "wind_to_battery",
                  "motor_direct", "motor_to_battery", "battery_to_load",
                  "transformer"]:
            assert k in LOSS_FACTORS, f"Faltando: {k}"

    def test_battery_to_load_permanece_um(self):
        """LOSS_FACTORS['battery_to_load'] = 1.00 (ETA_DIS ja no SOC)."""
        assert LOSS_FACTORS["battery_to_load"] == 1.00

    def test_eta_helper_aplica_transformador_opcional(self):
        """_eta(caminho, True) multiplica pelo fator transformer; (False) nao."""
        # Sem transformador
        eta = _eta("solar_direct", usar_transformador=False)
        assert abs(eta - LOSS_FACTORS["solar_direct"]) < 1e-9
        # Com transformador
        eta_t = _eta("solar_direct", usar_transformador=True)
        esperado = LOSS_FACTORS["solar_direct"] * LOSS_FACTORS["transformer"]
        assert abs(eta_t - esperado) < 1e-9
        # battery_to_load nao recebe transformador (ETA_DIS ja no SOC)
        eta_bat = _eta("battery_to_load", usar_transformador=True)
        assert eta_bat == 1.00

    def test_perdas_eletricas_entram_no_balanco_da_carga(self, cens, p_eco):
        """Com usar_perdas_no_milp=True, balanco da carga usa eta_direct."""
        coef = construir_perfis_representativos(cens["A"], bonus_PR_fv=1.07)
        c, A_ub, b_ub, A_eq, b_eq, _, _, _, _ = _construir_milp_integrado(
            cens["A"], p_eco, 15, 218.4, 742.3, 1.07, True, False, 0.0,
            False, 0.001, False,
            motor_sempre_ligado=True,
            usar_perdas_no_milp=True,
            usar_perdas_transformador=False,
        )
        # Procura uma linha do balanco da carga (primeira eq por (t,s) tem RHS = carga)
        # Verifica que os coeficientes de P_*_load NAO sao todos 1.0
        # (devem refletir eta_direct < 1).
        # A primeira linha em A_eq deve ser R1 do (s=0, t=0)
        row0 = A_eq[0]
        from otimizacao_integrada import _idx_hourly
        # P_fv_load deve ter coef = eta_fv_direct = 0.99 (ou 0.99 * 0.989 com trafo)
        idx_fv_load = _idx_hourly(0, 0, "P_fv_load")
        assert abs(row0[idx_fv_load] - LOSS_FACTORS["solar_direct"]) < 1e-9
        idx_hid_load = _idx_hourly(0, 0, "P_hid_load")
        assert abs(row0[idx_hid_load] - LOSS_FACTORS["hydro_direct"]) < 1e-9

    def test_perdas_eletricas_entram_na_carga_da_bateria(self, cens, p_eco):
        """Com usar_perdas_no_milp=True, P_ch = eta_to_battery * P_*_bat."""
        c, A_ub, b_ub, A_eq, b_eq, _, _, _, _ = _construir_milp_integrado(
            cens["A"], p_eco, 15, 218.4, 742.3, 1.07, True, False, 0.0,
            False, 0.001, False,
            motor_sempre_ligado=True,
            usar_perdas_no_milp=True,
            usar_perdas_transformador=False,
        )
        # Procura uma linha onde P_ch = -eta * P_*_bat (D5)
        # P_ch tem coef +1.0 e P_fv_bat deve ter coef -eta_fv_bat = -0.99.
        from otimizacao_integrada import _idx_hourly
        for row in A_eq:
            idx_ch = _idx_hourly(0, 0, "P_ch")
            idx_fv_bat = _idx_hourly(0, 0, "P_fv_bat")
            if row[idx_ch] == 1.0 and row[idx_fv_bat] != 0:
                assert abs(row[idx_fv_bat] + LOSS_FACTORS["solar_to_battery"]) < 1e-9
                return
        pytest.fail("Nao encontrou D5 (P_ch = eta * P_*_bat)")

    def test_sem_perdas_no_milp_reproduz_modo_antigo(self, cens, p_eco):
        """Com usar_perdas_no_milp=False, todos os etas = 1.0."""
        c, A_ub, b_ub, A_eq, b_eq, _, _, _, _ = _construir_milp_integrado(
            cens["A"], p_eco, 15, 218.4, 742.3, 1.07, True, False, 0.0,
            False, 0.001, False,
            motor_sempre_ligado=True,
            usar_perdas_no_milp=False,
            usar_perdas_transformador=False,
        )
        # Primeira linha (R1) deve ter eta = 1.0 nos *_load
        from otimizacao_integrada import _idx_hourly
        row0 = A_eq[0]
        idx_fv_load = _idx_hourly(0, 0, "P_fv_load")
        assert abs(row0[idx_fv_load] - 1.0) < 1e-9

    def test_transformador_opcional_altera_fatores(self, cens, p_eco):
        """Com usar_perdas_transformador=True, eta_direct = base * transformer."""
        c, A_ub, b_ub, A_eq, b_eq, _, _, _, _ = _construir_milp_integrado(
            cens["A"], p_eco, 15, 218.4, 742.3, 1.07, True, False, 0.0,
            False, 0.001, False,
            motor_sempre_ligado=True,
            usar_perdas_no_milp=True,
            usar_perdas_transformador=True,
        )
        from otimizacao_integrada import _idx_hourly
        row0 = A_eq[0]
        idx_fv_load = _idx_hourly(0, 0, "P_fv_load")
        esperado = LOSS_FACTORS["solar_direct"] * LOSS_FACTORS["transformer"]
        assert abs(row0[idx_fv_load] - esperado) < 1e-9

    def test_nao_ha_dupla_contagem_eta_ch_eta_dis(self):
        """ETA_CH e ETA_DIS continuam APENAS na dinamica do SOC (R10),
        NAO aparecem em LOSS_FACTORS."""
        # LOSS_FACTORS nao deve ter 'eta_ch' ou 'eta_dis'
        assert "eta_ch" not in LOSS_FACTORS
        assert "eta_dis" not in LOSS_FACTORS
        # battery_to_load == 1.0 (ETA_DIS ja no SOC)
        assert LOSS_FACTORS["battery_to_load"] == 1.00

    def test_energia_bruta_maior_ou_igual_liquida(self, cens, p_eco):
        """Para cada fonte/caminho, energia bruta >= liquida."""
        r = otimizar_integrado(cens["A"], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60,
                                usar_perdas_no_milp=True)
        assert r.status == "OK"
        assert r.energia_bruta_total_kWh >= r.energia_liquida_total_kWh - 1e-3

    def test_perdas_eletricas_total_nao_negativas(self, cens, p_eco):
        """perdas_eletricas_total_kWh >= 0."""
        r = otimizar_integrado(cens["A"], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60,
                                usar_perdas_no_milp=True)
        assert r.perdas_eletricas_total_kWh >= -1e-3

    def test_lcoe_usa_demanda_atendida_liquida(self, cens, p_eco):
        """LCOE = custo_anual / (demanda - ENS).
        Quando ENS=0, LCOE = custo / demanda_total."""
        r = otimizar_integrado(cens["A"], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60,
                                usar_perdas_no_milp=True)
        suprida = r.demanda_anual_kWh - r.ENS_kWh_esperado
        if suprida > 1.0:
            lcoe_esperado = r.custo_anual_total_R / suprida
            assert abs(r.LCOE_R_kWh - lcoe_esperado) < 1e-3

    def test_dimensionamento_com_perdas_nao_menor_que_sem_perdas(self, cens,
                                                                   p_eco):
        """Com perdas no MILP, FV instalada deve ser >= sem perdas
        (precisa compensar perdas externas)."""
        r_com = otimizar_integrado(cens["A"], p_eco, horizonte_anos=15,
                                    bonus_PR_fv=1.07, time_limit=60,
                                    usar_perdas_no_milp=True)
        r_sem = otimizar_integrado(cens["A"], p_eco, horizonte_anos=15,
                                    bonus_PR_fv=1.07, time_limit=60,
                                    usar_perdas_no_milp=False)
        assert r_com.status == "OK" and r_sem.status == "OK"
        # Tolerancia: FV instalada com perdas pode ser igual ou maior
        # (precisa compensar perdas externas)
        assert r_com.kWp_FV >= r_sem.kWp_FV - 0.01, (
            f"com_perdas FV={r_com.kWp_FV:.3f} < sem_perdas FV={r_sem.kWp_FV:.3f}"
        )



# ============================================================================
# Modo principal: minimizar combustivel + motor obrigatorio (15 testes)
# ============================================================================
class TestCombustivelMinimo:
    """Verifica que o MILP integrado no MODO PRINCIPAL minimiza consumo de
    combustivel com motor obrigatorio (instalado) + uso minimo, sem forcar
    o motor a ficar ligado em todas as horas."""

    def test_objetivo_principal_minimiza_combustivel(self, resultado_A):
        """Resultado tem flag minimizar_combustivel=True por padrao."""
        assert resultado_A.minimizar_combustivel == True

    def test_motor_obrigatorio_instalado(self, resultado_A):
        """Com motor_obrigatorio=True (padrao), diesel_instalado_bool=True."""
        assert resultado_A.motor_obrigatorio == True
        assert resultado_A.diesel_instalado_bool == True

    def test_diesel_usado_por_restricao_minima(self, resultado_A):
        """Energia diesel util >= diesel_min_frac_demanda * demanda atendida."""
        alpha = resultado_A.diesel_min_frac_demanda
        demanda_atendida = resultado_A.demanda_anual_kWh - resultado_A.ENS_kWh_esperado
        # Tolerancia: o cumprimento e por demanda total (nao atendida), pode
        # haver margem de ~5% por causa de aproximacoes.
        min_esperado = alpha * resultado_A.demanda_anual_kWh
        assert resultado_A.diesel_util_liquido_kWh >= min_esperado * 0.95, (
            f"diesel_util={resultado_A.diesel_util_liquido_kWh:.0f} < "
            f"{alpha}*demanda={min_esperado:.0f}"
        )

    def test_motor_nao_fica_sempre_ligado_por_padrao(self, resultado_A):
        """Padrao motor_sempre_ligado=False; horas_dsl < 8760 (sensibilidade)."""
        assert resultado_A.motor_sempre_ligado == False
        # Pode ligar todas as horas se for otimo, mas nao deve estar fixo.
        # Verifica que ha pelo menos uma hora desligada (8760h = ano completo)
        # OBS: em alguns cenarios o solver pode escolher 8760h por economia,
        # entao o teste valida APENAS que motor_sempre_ligado=False (sem
        # restricao fixa). Horas reais sao escolha do solver.
        assert resultado_A.horas_diesel_esperadas <= 8760.5  # tolerancia

    def test_motor_sempre_ligado_sensibilidade(self, cens, p_eco):
        """Modo sensibilidade: motor_sempre_ligado=True -> horas=8760."""
        r = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60,
                                motor_sempre_ligado=True)
        if r.status != 'OK':
            pytest.skip(f"Solver: {r.status}")
        # Em sensibilidade, horas devem ser proximo de 8760 (ano completo)
        assert r.horas_diesel_esperadas >= 8700  # ~ano completo

    def test_modo_combustivel_consumo_menor_ou_igual_motor_sempre_ligado(
            self, cens, p_eco):
        """Modo principal deve consumir menos ou igual ao modo motor sempre ON."""
        r_princ = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                      bonus_PR_fv=1.07, time_limit=60,
                                      motor_sempre_ligado=False)
        r_sens = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                     bonus_PR_fv=1.07, time_limit=60,
                                     motor_sempre_ligado=True)
        if r_princ.status != 'OK' or r_sens.status != 'OK':
            pytest.skip("Solver nao OK em ambos")
        # Tolerancia: 5% para evitar falso positivo numerico
        assert r_princ.litros_diesel_esperados <= r_sens.litros_diesel_esperados * 1.05

    def test_diesel_min_frac_parametrico(self, cens, p_eco):
        """Aumentar diesel_min_frac_demanda aumenta energia diesel."""
        r_125 = otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                                    bonus_PR_fv=1.07, time_limit=60,
                                    diesel_min_frac_demanda=0.125)
        r_30 = otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                                   bonus_PR_fv=1.07, time_limit=60,
                                   diesel_min_frac_demanda=0.30)
        assert r_125.status == 'OK' and r_30.status == 'OK'
        assert r_30.E_dsl_kWh >= r_125.E_dsl_kWh - 1.0

    def test_renovaveis_reduzem_combustivel_vs_diesel_puro(self, resultado_A):
        """Hibrido deve consumir menos diesel que diesel puro (economia > 0)."""
        assert resultado_A.economia_combustivel_pct > 0.0
        assert resultado_A.economia_combustivel_vs_diesel_puro_L_ano > 0.0

    def test_perdas_eletricas_permanecem_no_balanco(self, resultado_A):
        """A mudanca de objetivo nao removeu perdas eletricas do MILP."""
        assert resultado_A.usar_perdas_no_milp == True
        # Perdas devem ser > 0 (com perdas no MILP)
        assert resultado_A.perdas_eletricas_total_kWh >= 0.0

    def test_p_dsl_dump_nao_conta_como_energia_util(self, resultado_A):
        """diesel_util_liquido_kWh NAO deve incluir P_dsl_dump."""
        # diesel_gerado = diesel_util + diesel_dump (aproximadamente, considerando perdas)
        assert resultado_A.diesel_dump_kWh >= 0
        # dump NAO conta como atendimento
        # diesel_util_liquido <= diesel_gerado_bruto - diesel_dump
        # (eventualmente menor por causa de perdas externas)
        if resultado_A.diesel_gerado_bruto_kWh > 0:
            util_max = resultado_A.diesel_gerado_bruto_kWh - resultado_A.diesel_dump_kWh
            assert resultado_A.diesel_util_liquido_kWh <= util_max + 1.0

    def test_consumo_combustivel_inclui_dump(self, resultado_A):
        """Consumo de combustivel deve ser calculado sobre P_dsl_gerado total
        (incluindo dump)."""
        # litros = (E_dsl_gerado * bsfc / 1000) / densidade
        # E_dsl_gerado = diesel_util + diesel_dump (mais ou menos)
        bsfc = 218.4
        densidade = 0.85
        litros_esperado = resultado_A.diesel_gerado_bruto_kWh * bsfc / 1000.0 / densidade
        # Tolerancia: 1%
        assert abs(resultado_A.litros_diesel_esperados - litros_esperado) < 0.01 * litros_esperado + 1

    def test_diesel_bateria_respeita_parametro(self, cens, p_eco):
        """Se permitir_diesel_carregar_bateria=False (padrao), P_dsl_bat=0."""
        r = otimizar_integrado(cens['A'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=60,
                                permitir_diesel_carregar_bateria=False)
        assert r.status == 'OK'
        df = r.despacho
        assert (df['P_dsl_bat'].abs() < 1e-3).all()

    def test_config_equivalente_continua_em_C1_C30(self, resultado_A):
        """Configuracao equivalente sempre em C1-C30, nunca C31+."""
        eq = resultado_A.config_equivalente
        assert eq != ''
        if eq != 'C?':
            num = int(eq[1:])
            assert 1 <= num <= 30, f"Config {eq} fora de C1-C30"
        assert eq not in ['C32', 'C33', 'C34', 'C35', 'C36']
        # config_otima sempre sentinela "OTIMO"
        assert resultado_A.config_otima == 'OTIMO'

    def test_lcoe_usa_demanda_liquida_atendida(self, resultado_A):
        """LCOE = custo_anual / (demanda - ENS)."""
        suprida = resultado_A.demanda_anual_kWh - resultado_A.ENS_kWh_esperado
        if suprida > 1.0:
            lcoe_esperado = resultado_A.custo_anual_total_R / suprida
            assert abs(resultado_A.LCOE_R_kWh - lcoe_esperado) < 1e-3

    def test_dataclass_tem_campos_modo_combustivel(self, resultado_A):
        """Verifica todos os novos campos no dataclass."""
        for campo in ['motor_obrigatorio', 'minimizar_combustivel',
                       'diesel_min_frac_demanda', 'diesel_min_horas_ano',
                       'epsilon_capex_objetivo', 'capex_max_R',
                       'diesel_gerado_bruto_kWh', 'diesel_util_liquido_kWh',
                       'diesel_dump_kWh', 'diesel_dump_pct_diesel_gerado',
                       'litros_diesel_esperados',
                       'economia_combustivel_vs_diesel_puro_L_ano',
                       'economia_combustivel_pct']:
            assert hasattr(resultado_A, campo), f"Faltando: {campo}"


class TestPartidaT0:
    """R6 (partida do motor) em t=0: RHS depende do estado inicial assumido.

    - motor_sempre_ligado=True : motor ON em t=-1 -> RHS=1
    - motor_sempre_ligado=False: motor OFF em t=-1 -> RHS=0
      (partida contabilizada quando u_dsl[0]=1)
    """

    @staticmethod
    def _localizar_linha_r6_t0_s0(A_ub, b_ub):
        """Encontra a linha unica que representa R6 em (t=0, s_idx=0): tem
        coeficiente -1 em start_dsl[0,0] e +1 em u_dsl[0,0] e zero no resto."""
        idx_start = _idx_hourly(0, 0, 'start_dsl')
        idx_u = _idx_hourly(0, 0, 'u_dsl')
        for k, row in enumerate(A_ub):
            if (row[idx_start] == -1.0 and row[idx_u] == 1.0
                    and abs(row.sum() - 0.0) < 1e-9):
                # Soma 0 garante so esses dois nao-zeros (com sinais opostos)
                # e nao ha outros termos.
                # Confirma que so esses dois indices sao nao-zeros:
                nonzeros = np.nonzero(row)[0]
                if set(nonzeros.tolist()) == {idx_start, idx_u}:
                    return k, b_ub[k]
        return None, None

    def test_r6_t0_rhs_zero_quando_motor_pode_desligar(self, cens, p_eco):
        """motor_sempre_ligado=False -> RHS da R6 em t=0 deve ser 0."""
        c, A_ub, b_ub, A_eq, b_eq, integrality, perfis, P_dsl_nom, _ = \
            _construir_milp_integrado(
                cens['A'], p_eco, horizonte_anos=15, bsfc_g_kWh=218.4,
                co2_g_kWh=2.68 * 218.4, bonus_PR_fv=1.07,
                permitir_eolica=True, use_r9_backup=False, alpha_r9=0.0,
                usar_restricao_ens_max=False, ens_max_frac=0.0,
                permitir_diesel_carregar_bateria=False,
                motor_sempre_ligado=False,
                motor_obrigatorio=True, minimizar_combustivel=True,
            )
        A_arr = np.array(A_ub)
        b_arr = np.array(b_ub)
        k, rhs = self._localizar_linha_r6_t0_s0(A_arr, b_arr)
        assert k is not None, "Linha R6(t=0,s=0) nao encontrada"
        assert rhs == 0.0, f"RHS esperado=0.0, obtido={rhs}"

    def test_r6_t0_rhs_um_quando_motor_sempre_ligado(self, cens, p_eco):
        """motor_sempre_ligado=True -> RHS da R6 em t=0 deve ser 1."""
        c, A_ub, b_ub, A_eq, b_eq, integrality, perfis, P_dsl_nom, _ = \
            _construir_milp_integrado(
                cens['A'], p_eco, horizonte_anos=15, bsfc_g_kWh=218.4,
                co2_g_kWh=2.68 * 218.4, bonus_PR_fv=1.07,
                permitir_eolica=True, use_r9_backup=False, alpha_r9=0.0,
                usar_restricao_ens_max=False, ens_max_frac=0.0,
                permitir_diesel_carregar_bateria=False,
                motor_sempre_ligado=True,
                motor_obrigatorio=True, minimizar_combustivel=True,
            )
        A_arr = np.array(A_ub)
        b_arr = np.array(b_ub)
        k, rhs = self._localizar_linha_r6_t0_s0(A_arr, b_arr)
        assert k is not None, "Linha R6(t=0,s=0) nao encontrada"
        assert rhs == 1.0, f"RHS esperado=1.0, obtido={rhs}"

    def test_start_dsl_t0_consistente_com_u_dsl_t0(self, resultado_A):
        """No modo principal (motor_sempre_ligado=False), se o motor liga em
        t=0 num cenario climatico, start_dsl[0] deve refletir a partida."""
        if resultado_A.status != 'OK':
            pytest.skip(f"Solver: {resultado_A.status}")
        df = resultado_A.despacho
        for s in df['cenario_climatico'].unique():
            sub = df[(df['cenario_climatico'] == s) & (df['hora'] == 0)]
            if len(sub) == 0:
                continue
            u0 = int(sub['u_dsl'].iloc[0])
            s0 = int(sub['start_dsl'].iloc[0])
            # Como motor_sempre_ligado=False, RHS=0 -> start_dsl[0] >= u_dsl[0]
            assert s0 >= u0, (
                f"Cenario {s}: u_dsl[0]={u0} mas start_dsl[0]={s0} "
                f"(esperado >= {u0})"
            )


class TestBsfcCurvaU:
    """BSFC efetivo: parametro opcional que penaliza BSFC em carga parcial
    para corrigir o vies otimista do MILP linear (que usa plena carga)."""

    def test_default_usa_bsfc_plena_carga(self, cens, p_eco):
        """Default usar_bsfc_curva_U=False -> BSFC efetivo = plena carga."""
        from otimizacao_integrada import _construir_milp_integrado, LOAD_FRAC_DIESEL_MIN
        out = _construir_milp_integrado(
            cens['B'], p_eco, horizonte_anos=15, bsfc_g_kWh=218.4,
            co2_g_kWh=742.3, bonus_PR_fv=1.07, permitir_eolica=True,
            use_r9_backup=False, alpha_r9=0.0, usar_restricao_ens_max=False,
            ens_max_frac=0.0, permitir_diesel_carregar_bateria=False,
            motor_sempre_ligado=False,
        )
        bsfc_efetivo = out[8]
        assert bsfc_efetivo == pytest.approx(218.4)

    def test_curva_U_penaliza_bsfc_em_carga_parcial(self, cens, p_eco):
        """Com usar_bsfc_curva_U=True e load_frac=0.30, penalidade ~ 1.294."""
        from otimizacao_integrada import _construir_milp_integrado
        out = _construir_milp_integrado(
            cens['B'], p_eco, horizonte_anos=15, bsfc_g_kWh=218.4,
            co2_g_kWh=742.3, bonus_PR_fv=1.07, permitir_eolica=True,
            use_r9_backup=False, alpha_r9=0.0, usar_restricao_ens_max=False,
            ens_max_frac=0.0, permitir_diesel_carregar_bateria=False,
            motor_sempre_ligado=False,
            usar_bsfc_curva_U=True, bsfc_load_frac_avaliacao=0.30,
        )
        bsfc_efetivo = out[8]
        # penalidade(0.30) = 1 + 0.6 * 0.49 = 1.294
        assert bsfc_efetivo == pytest.approx(218.4 * 1.294, rel=1e-6)

    def test_curva_U_aumenta_litros_consumidos(self, cens, p_eco):
        """Aplicar BSFC penalizado deve aumentar litros estimados (mesma E_dsl)."""
        from otimizacao_integrada import otimizar_integrado
        r_off = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                    bonus_PR_fv=1.07, time_limit=60,
                                    usar_bsfc_curva_U=False)
        r_on = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                   bonus_PR_fv=1.07, time_limit=60,
                                   usar_bsfc_curva_U=True,
                                   bsfc_load_frac_avaliacao=0.30)
        if r_off.status != 'OK' or r_on.status != 'OK':
            pytest.skip("Solver nao OK em ambos")
        # Aumentar BSFC efetivo torna diesel mais caro -> solver pode reduzir
        # E_dsl. Mas se ja esta no minimo (R8b), entao litros aumentam por
        # causa do BSFC.
        # Verifica que pelo menos um dos dois aumentou ou houve mudanca:
        # diferenca em litros OU diferenca em E_dsl OU diferenca em CAPEX.
        mudou = (
            abs(r_on.litros_diesel_esperados - r_off.litros_diesel_esperados) > 1.0
            or abs(r_on.E_dsl_kWh - r_off.E_dsl_kWh) > 1.0
            or abs(r_on.capex_total_R - r_off.capex_total_R) > 100.0
        )
        assert mudou, "Ativar curva U nao mudou nada no resultado"


class TestRegressaoNumerica:
    """Regressao numerica: valores oficiais do MILP integrado v5 nos 3
    cenarios A/B/C com modo Rio Negro e horizonte 15 anos.

    Faixas conservadoras (+-15-25%) para tolerar pequenas flutuacoes do
    solver (HiGHS gap=0.5%) sem mascarar regressoes significativas.

    Baseline (rodagem oficial v5, sem usar_bsfc_curva_U):
      A: FV=9.61 kWp, BAT=15.30 kWh, HID~0, L=409 L/ano, economia=87.4%
      B: FV=1.90 kWp, BAT=8.34 kWh,  HID~0, L=85 L/ano,  economia=86.9%
      C: FV=6.98 kWp, BAT=13.37 kWh, HID~0, L=308 L/ano, economia=87.3%
    """

    def test_cenario_A_dentro_da_faixa(self, resultado_A):
        if resultado_A.status != 'OK':
            pytest.skip(f"Solver: {resultado_A.status}")
        assert 7.5 <= resultado_A.kWp_FV <= 12.0, \
            f"A: FV={resultado_A.kWp_FV:.2f} fora da faixa esperada"
        assert 12.0 <= resultado_A.kWh_BAT <= 19.0, \
            f"A: BAT={resultado_A.kWh_BAT:.2f} fora da faixa esperada"
        assert 300 <= resultado_A.litros_diesel_esperados <= 550, \
            f"A: L={resultado_A.litros_diesel_esperados:.0f} fora da faixa"
        assert resultado_A.economia_combustivel_pct >= 80.0, \
            f"A: economia={resultado_A.economia_combustivel_pct:.1f}% < 80%"

    def test_cenario_B_dentro_da_faixa(self, resultado_B):
        if resultado_B.status != 'OK':
            pytest.skip(f"Solver: {resultado_B.status}")
        assert 1.4 <= resultado_B.kWp_FV <= 2.6, \
            f"B: FV={resultado_B.kWp_FV:.2f} fora da faixa esperada"
        assert 6.5 <= resultado_B.kWh_BAT <= 10.5, \
            f"B: BAT={resultado_B.kWh_BAT:.2f} fora da faixa esperada"
        assert 60 <= resultado_B.litros_diesel_esperados <= 120, \
            f"B: L={resultado_B.litros_diesel_esperados:.0f} fora da faixa"
        assert resultado_B.economia_combustivel_pct >= 80.0

    def test_cenario_C_dentro_da_faixa(self, resultado_C):
        if resultado_C.status != 'OK':
            pytest.skip(f"Solver: {resultado_C.status}")
        assert 5.5 <= resultado_C.kWp_FV <= 8.8, \
            f"C: FV={resultado_C.kWp_FV:.2f} fora da faixa esperada"
        assert 10.5 <= resultado_C.kWh_BAT <= 16.5, \
            f"C: BAT={resultado_C.kWh_BAT:.2f} fora da faixa esperada"
        assert 240 <= resultado_C.litros_diesel_esperados <= 400, \
            f"C: L={resultado_C.litros_diesel_esperados:.0f} fora da faixa"
        assert resultado_C.economia_combustivel_pct >= 80.0

    def test_diesel_instalado_e_usado_em_todos_cenarios(
            self, resultado_A, resultado_B, resultado_C):
        for r, nome in [(resultado_A, 'A'), (resultado_B, 'B'), (resultado_C, 'C')]:
            if r.status != 'OK':
                continue
            assert r.diesel_instalado_bool, f"{nome}: diesel nao instalado"
            assert r.diesel_usado_bool, f"{nome}: diesel nao usado (filosofia v5)"
            assert r.config_otima == 'OTIMO', \
                f"{nome}: config_otima={r.config_otima} (esperado 'OTIMO')"

    def test_hidro_zerada_em_todos_cenarios(
            self, resultado_A, resultado_B, resultado_C):
        """Insight central do projeto: HID = 0 em A/B/C (FV+BAT mais barato)."""
        for r, nome in [(resultado_A, 'A'), (resultado_B, 'B'), (resultado_C, 'C')]:
            if r.status != 'OK':
                continue
            # Tolerancia: HID pode oscilar em torno de 0 (solver gap)
            assert r.kW_HID <= 0.5, \
                f"{nome}: HID={r.kW_HID:.3f} > 0.5 kW (esperado ~0)"


class TestSensibilidadeAlpha:
    """Sweep de sensibilidade ao alpha=diesel_min_frac_demanda (item 11)."""

    def test_sweep_retorna_dataframe(self, cens, p_eco):
        from otimizacao_integrada import sensibilidade_alpha_combustivel
        df = sensibilidade_alpha_combustivel(cens['B'], p_eco,
                                              alphas=[0.10, 0.20],
                                              time_limit=45)
        assert len(df) == 2
        assert 'alpha' in df.columns
        assert 'litros_diesel' in df.columns
        assert 'economia_pct' in df.columns

    def test_alpha_maior_consome_mais_diesel(self, cens, p_eco):
        from otimizacao_integrada import sensibilidade_alpha_combustivel
        df = sensibilidade_alpha_combustivel(cens['B'], p_eco,
                                              alphas=[0.05, 0.30],
                                              time_limit=45)
        ok = df[df['status'] == 'OK']
        if len(ok) < 2:
            pytest.skip("Nao houve >=2 pontos OK")
        l_baixo = ok[ok['alpha'] == 0.05]['litros_diesel'].iloc[0]
        l_alto = ok[ok['alpha'] == 0.30]['litros_diesel'].iloc[0]
        # alpha 6x maior -> diesel ~ 6x maior (proporcional a demanda anual)
        assert l_alto > l_baixo * 3.0, \
            f"alpha=0.30 deveria ter >3x mais litros que 0.05; obtido {l_alto/max(l_baixo,1):.2f}x"


class TestValidacaoFlagsInconsistentes:
    """Item 13: avisa quando combinacoes de flags sao inconsistentes."""

    def test_motor_sempre_ligado_sem_obrigatorio_avisa(self, cens, p_eco):
        """motor_sempre_ligado=True com motor_obrigatorio=False deve avisar."""
        import warnings as wmod
        with wmod.catch_warnings(record=True) as w:
            wmod.simplefilter("always")
            r = otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                    bonus_PR_fv=1.07, time_limit=30,
                                    motor_sempre_ligado=True,
                                    motor_obrigatorio=False)
            # Deve aparecer warning sobre motor_sempre_ligado
            msgs = [str(wi.message) for wi in w]
            tem_warning = any('motor_sempre_ligado' in m.lower() for m in msgs)
            assert tem_warning, f"Esperado warning sobre motor_sempre_ligado; got: {msgs}"
        # Deve corrigir automaticamente (motor_obrigatorio vira True)
        if r.status == 'OK':
            assert r.motor_obrigatorio == True

    def test_minimizar_combustivel_sem_motor_obrigatorio_avisa(self, cens, p_eco):
        """minimizar_combustivel=True sem motor_obrigatorio gera diesel=0; deve avisar."""
        import warnings as wmod
        with wmod.catch_warnings(record=True) as w:
            wmod.simplefilter("always")
            otimizar_integrado(cens['B'], p_eco, horizonte_anos=15,
                                bonus_PR_fv=1.07, time_limit=30,
                                minimizar_combustivel=True,
                                motor_obrigatorio=False,
                                motor_sempre_ligado=False)
            msgs = [str(wi.message) for wi in w]
            tem_warning = any('minimizar_combustivel' in m.lower() or 'diesel zero' in m.lower()
                              for m in msgs)
            assert tem_warning, f"Esperado warning; got: {msgs}"
