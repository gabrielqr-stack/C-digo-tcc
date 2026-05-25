"""Testes do modulo fontes_renovaveis.py — modelos FV, eolica, bateria, diesel."""
import numpy as np
import pytest

from fontes_renovaveis import (
    BAT_CICLOS_NOMINAIS, BAT_DOD_MAX, BAT_ETA_ROUND_TRIP, BAT_TEMP_REF_C,
    BSFC_PADRAO_G_KWH, MANAUS_T_MEDIA_C, V_RIO_NEGRO_MENSAL_MS,
    ModeloBateria, ModeloEolico, ModeloFotovoltaico, ModeloGeradorDiesel,
    ModeloHidrocinetica, gerar_perfil_velocidade_rio_horario,
)


# ─── Bateria ─────────────────────────────────────────────────────────────
class TestModeloBateria:
    def test_capacidade_inicial_eh_nominal(self):
        bat = ModeloBateria(capacidade_kWh=10.0)
        assert bat.capacidade_efetiva_ano(1) == pytest.approx(10.0)

    def test_throughput_eol_consistente(self):
        bat = ModeloBateria(capacidade_kWh=20.0)
        # EOL = capacidade * ciclos_nom * DoD = 20 * 6000 * 0.80 = 96000
        assert bat.throughput_eol_kWh == pytest.approx(96000.0)

    def test_degradacao_calendario_isolada(self):
        bat = ModeloBateria(capacidade_kWh=10.0)
        # Sem ciclos: capacidade = (1 - 0.02)^(ano-1) * C0
        cap_5 = bat.capacidade_efetiva_ano(5, throughput_kWh=0.0)
        esperado = 10.0 * (1 - 0.02) ** 4
        assert cap_5 == pytest.approx(esperado, rel=1e-6)

    def test_degradacao_combinada_monotonica(self):
        """Capacidade deve cair monotonicamente com o ano."""
        bat = ModeloBateria(capacidade_kWh=10.0)
        caps = [bat.capacidade_efetiva_ano(a) for a in range(1, 13)]
        assert all(caps[i] >= caps[i+1] for i in range(len(caps)-1))

    def test_degradacao_eol_atinge_perda_esperada(self):
        """No fim da vida nominal, capacidade deve estar perto de 80% (LFP)."""
        bat = ModeloBateria(capacidade_kWh=10.0)
        # Throughput EOL implica perda_eol=20% por ciclos
        # + degrad calendario ~21% em 12 anos -> ~73% restante
        cap_eol = bat.capacidade_efetiva_ano(12) / 10.0
        assert 0.65 < cap_eol < 0.80

    def test_carregar_respeita_DoD(self):
        bat = ModeloBateria(capacidade_kWh=10.0)
        bat.SoC = bat.SoC_min  # bateria descarregada
        # Carrega muito alem do limite
        aceita = bat.carregar(1000.0, dt_h=1.0)
        # SoC nao deve passar de SoC_max (1.0)
        assert bat.SoC <= 1.0 + 1e-9
        # Energia aceita deve ser positiva
        assert aceita > 0

    def test_descarregar_respeita_DoD_min(self):
        bat = ModeloBateria(capacidade_kWh=10.0)
        bat.SoC = 1.0
        # Descarrega muito alem do limite
        bat.descarregar(1000.0, dt_h=1.0)
        assert bat.SoC >= bat.SoC_min - 1e-9

    def test_temperatura_ref_sem_aceleracao(self):
        """Em T = T_ref, fator_temperatura = 1.0 (sem aceleracao)."""
        bat = ModeloBateria(capacidade_kWh=10.0, temperatura_media_C=BAT_TEMP_REF_C)
        assert bat.fator_temperatura() == pytest.approx(1.0)

    def test_temperatura_abaixo_ref_nao_acelera(self):
        """T < T_ref nao acelera (modelo unilateral, lado quente)."""
        bat = ModeloBateria(capacidade_kWh=10.0, temperatura_media_C=15.0)
        assert bat.fator_temperatura() == pytest.approx(1.0)

    def test_temperatura_manaus_aumenta_degradacao(self):
        """Manaus T_avg=27.3 deve dar fator ~1.115 (+11.5%)."""
        bat = ModeloBateria(capacidade_kWh=10.0,
                            temperatura_media_C=MANAUS_T_MEDIA_C)
        # f_temp = 1 + 0.05 * (27.3 - 25) = 1.115
        assert bat.fator_temperatura() == pytest.approx(1.115, rel=1e-3)

    def test_capacidade_ano_5_pior_em_manaus(self):
        """Bateria em Manaus (27.3C) degrada mais rapido que em 25C."""
        bat_25 = ModeloBateria(capacidade_kWh=10.0, temperatura_media_C=25.0)
        bat_man = ModeloBateria(capacidade_kWh=10.0,
                                 temperatura_media_C=MANAUS_T_MEDIA_C)
        cap_25 = bat_25.capacidade_efetiva_ano(5)
        cap_man = bat_man.capacidade_efetiva_ano(5)
        assert cap_man < cap_25

    def test_clone_com_capacidade_preserva_temperatura(self):
        """clone_com_capacidade deve preservar temperatura_media_C."""
        bat = ModeloBateria(capacidade_kWh=10.0,
                             temperatura_media_C=MANAUS_T_MEDIA_C)
        clone = bat.clone_com_capacidade(20.0)
        assert clone.capacidade_kWh == 20.0
        assert clone.temperatura_media_C == MANAUS_T_MEDIA_C

    def test_round_trip_efficiency(self):
        """Round-trip: bateria vazia -> carrega -> esvazia. Razao = eta_round_trip."""
        bat = ModeloBateria(capacidade_kWh=20.0)
        bat.SoC = bat.SoC_min  # comeca vazia (SoC=0.20)
        E_aceita = bat.carregar(20.0, dt_h=1.0)  # carrega ate cheia
        E_desc = bat.descarregar(50.0, dt_h=1.0)  # descarrega ate vazia
        # Razao recebida/aceita = eta_round_trip (sqrt na entrada * sqrt na saida)
        razao = E_desc / E_aceita
        assert razao == pytest.approx(BAT_ETA_ROUND_TRIP, rel=2e-2)


# ─── Diesel ──────────────────────────────────────────────────────────────
class TestModeloGeradorDiesel:
    def test_bsfc_minimo_em_plena_carga(self):
        """A curva U tem minimo em plena carga (1.0)."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=BSFC_PADRAO_G_KWH)
        bsfc_full = ger.bsfc_carga_parcial(1.0)
        for carga in [0.3, 0.5, 0.7, 0.9]:
            assert ger.bsfc_carga_parcial(carga) >= bsfc_full - 1e-6

    def test_bsfc_carga_30pct_30pct_pior(self):
        """Em 30% de carga, BSFC deve ser ~30% pior que em plena carga."""
        bsfc_nom = 218.4
        ger = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=bsfc_nom)
        bsfc_30 = ger.bsfc_carga_parcial(0.30)
        # penalidade = 1 + 0.6*(1-0.3)^2 = 1 + 0.6*0.49 = 1.294
        assert bsfc_30 == pytest.approx(bsfc_nom * 1.294, rel=1e-3)

    def test_consumo_zero_quando_potencia_zero(self):
        ger = ModeloGeradorDiesel(pot_nominal_kW=10.0, BSFC_g_kWh=BSFC_PADRAO_G_KWH)
        assert ger.consumo_litros_hora(0.0) == 0.0

    def test_consumo_proporcional_aproximado(self):
        """Em plena carga, consumo (L/h) = BSFC * P / (densidade * 1000)."""
        ger = ModeloGeradorDiesel(pot_nominal_kW=100.0, BSFC_g_kWh=218.4)
        L_h = ger.consumo_litros_hora(100.0)
        # 218.4 g/kWh * 100 kW = 21840 g/h = 21.84 kg/h / 0.85 = 25.69 L/h
        assert L_h == pytest.approx(25.69, rel=1e-2)


# ─── FV ──────────────────────────────────────────────────────────────────
class TestModeloFotovoltaico:
    def test_potencia_zero_sem_irradiancia(self):
        fv = ModeloFotovoltaico(pot_instalada_kWp=10.0)
        P = fv.potencia_horaria(np.array([0.0]), np.array([25.0]))
        assert P[0] == pytest.approx(0.0)

    def test_potencia_proporcional_irradiancia_baixa_T(self):
        fv = ModeloFotovoltaico(pot_instalada_kWp=10.0)
        # GHI=1000 W/m2, T=25C (STC) -> P = 10 * 1.0 * fator_T * 0.96
        P = fv.potencia_horaria(np.array([1000.0]), np.array([25.0]))
        # T_cel = 25 + (45-20)/800 * 1000 = 56.25 C
        # fator_T = 1 - 0.003*(56.25-25) = 0.906
        # P_dc = 10 * 1 * 0.906 = 9.06
        # P_ac = 9.06 * 0.96 = 8.70
        assert P[0] == pytest.approx(8.70, rel=1e-2)

    def test_degradacao_decrescente(self):
        fv = ModeloFotovoltaico(pot_instalada_kWp=10.0)
        # Ano 1: 1% perda; ano 2+: 0.4%
        f1 = fv.fator_degradacao(1)
        f2 = fv.fator_degradacao(2)
        f10 = fv.fator_degradacao(10)
        assert f1 > f2 > f10
        assert f1 == pytest.approx(0.99)


# ─── Eolica ──────────────────────────────────────────────────────────────
class TestModeloEolico:
    def test_potencia_zero_abaixo_partida(self):
        eol = ModeloEolico(pot_nominal_kW=1.0)
        # Vento a 1 m/s (abaixo de v_partida=2)
        P = eol.potencia_horaria(np.array([1.0]))
        assert P[0] == 0.0

    def test_potencia_zero_acima_corte(self):
        eol = ModeloEolico(pot_nominal_kW=1.0)
        # Vento a 25 m/s (acima de v_corte=20)
        P = eol.potencia_horaria(np.array([25.0]))
        assert P[0] == 0.0

    def test_potencia_nominal_em_v_nominal(self):
        eol = ModeloEolico(pot_nominal_kW=1.0, altura_hub_m=10.0)
        # Vento na altura do hub = v_nominal
        P = eol.potencia_horaria(np.array([10.0]))
        assert P[0] == pytest.approx(1.0, rel=1e-3)


# ─── Hidrocinetica ──────────────────────────────────────────────────────
class TestModeloHidrocinetica:
    def test_potencia_zero_abaixo_partida(self):
        hid = ModeloHidrocinetica(pot_nominal_kW=1.0, v_partida_ms=0.5)
        P = hid.potencia_horaria(np.array([0.3]))
        assert P[0] == 0.0

    def test_potencia_zero_acima_corte(self):
        hid = ModeloHidrocinetica(pot_nominal_kW=1.0, v_corte_ms=3.5)
        P = hid.potencia_horaria(np.array([5.0]))
        assert P[0] == 0.0

    def test_potencia_nominal_em_v_nominal(self):
        hid = ModeloHidrocinetica(pot_nominal_kW=2.0, v_nominal_ms=1.5)
        # Velocidade = nominal -> pot_nominal
        P = hid.potencia_horaria(np.array([1.5]))
        assert P[0] == pytest.approx(2.0)
        # Velocidade > nominal mas < corte -> mantem nominal
        P = hid.potencia_horaria(np.array([2.5]))
        assert P[0] == pytest.approx(2.0)

    def test_potencia_cubica_entre_partida_e_nominal(self):
        hid = ModeloHidrocinetica(pot_nominal_kW=1.0, v_partida_ms=0.5,
                                   v_nominal_ms=1.5)
        # No meio do range, frac = 0.5, P = 0.125 * pot_nominal
        v_meio = (0.5 + 1.5) / 2
        P = hid.potencia_horaria(np.array([v_meio]))
        assert P[0] == pytest.approx(0.125 * 1.0)

    def test_degradacao_anual(self):
        hid = ModeloHidrocinetica(pot_nominal_kW=1.0)
        f1 = hid.fator_degradacao(1)
        f10 = hid.fator_degradacao(10)
        assert f1 == 1.0
        assert f10 < f1

    def test_pot_vetorizada(self):
        """Aceita array com varias velocidades."""
        hid = ModeloHidrocinetica(pot_nominal_kW=1.0)
        v = np.array([0.3, 0.7, 1.0, 1.5, 2.0, 4.0])
        P = hid.potencia_horaria(v)
        assert len(P) == len(v)
        assert P[0] == 0.0   # abaixo partida
        assert P[5] == 0.0   # acima corte
        assert P[3] == pytest.approx(1.0)  # nominal


# ─── Perfil horario Rio Negro ───────────────────────────────────────────
class TestPerfilRio:
    def test_dimensao_8760(self):
        v = gerar_perfil_velocidade_rio_horario(seed=42, n_horas=8760)
        assert len(v) == 8760

    def test_velocidade_positiva(self):
        v = gerar_perfil_velocidade_rio_horario(seed=42)
        assert (v >= 0).all()

    def test_sazonalidade_cheia_maior_que_estiagem(self):
        """Junho (cheia, v=1.55) > Outubro (estiagem, v=0.65)."""
        v = gerar_perfil_velocidade_rio_horario(seed=42)
        # Junho ~ horas 3624-4344 (dia 152 a 181)
        # Outubro ~ horas 6552-7296 (dia 273 a 304)
        v_junho = v[3624:4344].mean()
        v_outubro = v[6552:7296].mean()
        assert v_junho > v_outubro

    def test_velocidades_mensais_consistentes(self):
        """A media anual deve estar entre min e max mensal."""
        v = gerar_perfil_velocidade_rio_horario(seed=42)
        media = v.mean()
        assert V_RIO_NEGRO_MENSAL_MS.min() <= media <= V_RIO_NEGRO_MENSAL_MS.max() + 0.1
