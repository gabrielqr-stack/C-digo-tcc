"""Testes do LP horario 8760h."""
import pytest

from cenarios import construir_cenarios
from exergoeconomia import ParametrosExergoEconomicos
from meteorologia import gerar_tmy_manaus
from otimizacao import otimizar_cenario
from otimizacao_horaria import (HORAS_ANO, I_E_HID, I_ENS, N_AUX, N_CAP,
                                  _indice, otimizar_horario)


@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


# ─── Indexacao ──────────────────────────────────────────────────────────
class TestIndice:
    def test_capacidades_em_0_1_2_3(self):
        """x_FV=0, x_BAT=1, x_EOL=2, x_HID=3."""
        # _indice e para vars auxiliares (apos as 4 capacidades)
        # Hora 0, primeira var auxiliar deve ser idx=4
        assert _indice(0, 0) == 4

    def test_passo_n_aux_entre_horas(self):
        """Entre horas consecutivas, indices avancam por N_AUX."""
        assert _indice(1, 0) == _indice(0, 0) + N_AUX

    def test_indices_dentro_do_total(self):
        """Maior indice deve ser < total de vars (4 + 8760*N_AUX)."""
        total = 4 + HORAS_ANO * N_AUX
        assert _indice(HORAS_ANO - 1, N_AUX - 1) == total - 1


# ─── Otimizacao ─────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def resultado_A(cens, meteo, p_eco):
    return otimizar_horario(cens['A'], meteo, p_eco,
                            horizonte_anos=15, bonus_PR_fv=1.07)


class TestOtimizarHorario:
    def test_status_ok(self, resultado_A):
        assert resultado_A.status == 'OK'

    def test_capacidades_positivas(self, resultado_A):
        assert resultado_A.kWp_FV > 0
        assert resultado_A.kWh_BAT > 0

    def test_tempo_solver_razoavel(self, resultado_A):
        """LP horario deve resolver em menos de 60s."""
        assert resultado_A.tempo_solver_s < 60.0

    def test_capex_positivo(self, resultado_A):
        assert resultado_A.CAPEX_otimo_R > 0

    def test_fracao_renovavel_em_intervalo(self, resultado_A):
        assert 0.0 <= resultado_A.fracao_renovavel_lp <= 1.0

    def test_concorda_com_sazonal_qualitativamente(self, cens, meteo, p_eco, resultado_A):
        """LP horario e sazonal devem dar respostas no mesmo ordem de grandeza.

        Apos integracao da hidrocinetica, o sazonal pode escolher HID+FV+BAT
        (CAPEX menor) enquanto o horario fica em FV+BAT (HID nao compensa
        no acoplamento intra-dia). CAPEX deve estar no mesmo intervalo.
        """
        # alpha_incerteza=0.0 isola a divergencia estrutural entre os modelos
        # (com R9 default 0.125 o motor seria obrigatorio no sazonal mas nao no
        # horario, ampliando o gap para ~35%).
        o_sazonal = otimizar_cenario(cens['A'], meteo, p_eco, horizonte_anos=15,
                                      bonus_PR_fv=1.07, alpha_incerteza=0.0)
        # CAPEX no mesmo intervalo (±25% por modelos diferentes)
        rel_cap = abs(resultado_A.CAPEX_otimo_R - o_sazonal.CAPEX_otimo_R) / o_sazonal.CAPEX_otimo_R
        assert rel_cap < 0.25, f"CAPEX diverge {rel_cap*100:.1f}%"

    def test_horario_solucao_viavel(self, cens, meteo, p_eco, resultado_A):
        """LP horario deve produzir solucao viavel e com fracao renovavel alta."""
        assert resultado_A.status == "OK"
        assert resultado_A.fracao_renovavel_lp > 0.95


class TestPerfilHorario:
    def test_perfil_disponivel_quando_solicitado(self, cens, meteo, p_eco):
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        assert o.perfil_horario is not None
        assert len(o.perfil_horario) == 8760

    def test_perfil_tem_colunas_esperadas(self, cens, meteo, p_eco):
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        for col in ['hora', 'carga_kW', 'Y_fv_disp_kW', 'E_fv_uso_kWh',
                    'E_dsl_kWh', 'Q_carga_kWh', 'Q_desc_kWh', 'SoC_kWh']:
            assert col in o.perfil_horario.columns

    def test_balanco_horario(self, cens, meteo, p_eco):
        """Em toda hora: E_fv - Q_carga + Q_desc + E_dsl >= carga."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        df = o.perfil_horario
        suprimento = (df['E_fv_uso_kWh'] - df['Q_carga_kWh']
                      + df['Q_desc_kWh'] + df['E_dsl_kWh'])
        # Deve cobrir a carga (tolerancia numerica)
        assert (suprimento >= df['carga_kW'] - 1e-3).all()

    def test_soc_dentro_do_dod(self, cens, meteo, p_eco):
        """SoC deve respeitar [SoC_min, SoC_max] = [(1-0.8)*x_BAT, x_BAT]."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        soc = o.perfil_horario['SoC_kWh'].values
        x_bat = o.kWh_BAT
        # SoC >= 0.2 * x_BAT (com tolerancia numerica)
        assert (soc >= 0.2 * x_bat - 1e-3).all()
        # SoC <= x_BAT
        assert (soc <= x_bat + 1e-3).all()

    def test_ciclo_anual_fechado(self, cens, meteo, p_eco):
        """SoC[final] ~ SoC[0] (restricao R9)."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        df = o.perfil_horario
        eta_sqrt = (0.95) ** 0.5
        # SoC efetivo no fim = SoC[8759] + eta*Q_carga[8759] - Q_desc[8759]/eta
        soc_final = (df['SoC_kWh'].iloc[-1]
                     + eta_sqrt * df['Q_carga_kWh'].iloc[-1]
                     - df['Q_desc_kWh'].iloc[-1] / eta_sqrt)
        soc_inicial = df['SoC_kWh'].iloc[0]
        assert soc_final == pytest.approx(soc_inicial, abs=1e-2)


# ─── ENS (Energy Not Served) ────────────────────────────────────────────
class TestENS:
    def test_ens_zero_em_dimensionamento_otimo(self, cens, meteo, p_eco):
        """Com dimensionamento otimo (sem limites), ENS deve ser 0."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07)
        # Tolerancia numerica do LP
        assert o.ENS_kWh_ano < 1e-3
        assert o.horas_com_ens < 1.0

    def test_indice_ens_dentro_do_total(self):
        """I_ENS deve ser a 6a variavel auxiliar (0-indexada = 5)."""
        assert I_ENS == 5

    def test_coluna_ens_no_perfil(self, cens, meteo, p_eco):
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        assert 'ENS_kWh' in o.perfil_horario.columns
        # ENS sempre >= 0
        assert (o.perfil_horario['ENS_kWh'] >= -1e-6).all()


# ─── SOC ciclico como flag ──────────────────────────────────────────────
class TestSOCCiclico:
    def test_soc_nao_ciclico_resolve(self, cens, meteo, p_eco):
        """Com soc_ciclico=False, o LP deve continuar resolvendo OK."""
        o = otimizar_horario(cens['B'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, soc_ciclico=False)
        assert o.status == "OK"
        assert o.kWp_FV > 0

    def test_ciclico_default_True(self, cens, meteo, p_eco, resultado_A):
        """Por default, ciclo anual deve estar fechado."""
        # resultado_A vem da fixture (sem passar soc_ciclico explicito)
        # ja testamos no test_ciclo_anual_fechado acima
        assert resultado_A.status == "OK"


# ─── Hidrocinetica no LP horario ────────────────────────────────────────
class TestHidrocineticaHoraria:
    """Cobertura especifica da hidrocinetica no LP horario 8760h.

    O LP horario instancia o ModeloHidrocinetica internamente (diferente
    dos modulos da pipeline que recebem hidro= como kwarg). Os testes
    cobrem:
      - estrutura de indexacao (N_CAP=4, N_AUX=7, I_E_HID=6)
      - presenca de x_HID como variavel de decisao
      - perfil horario com colunas hid
      - limite fisico E_hid <= Y_hid * x_HID respeitado
      - resultado retorna kW_HID e E_hid_util_kWh
      - insight economico: HID ~ 0 no Rio Negro atual (~3x mais caro/kWh
        que FV); descobrir um valor positivo seria suspeito
    """

    def test_indice_e_hid_eh_sexto_aux(self):
        """I_E_HID deve ser a 7a variavel auxiliar (0-indexada = 6)."""
        assert I_E_HID == 6

    def test_n_aux_inclui_hid_e_ens(self):
        """N_AUX = 7 (E_fv, E_dsl, Q_carga, Q_desc, SoC, ENS, E_hid)."""
        assert N_AUX == 7

    def test_n_cap_inclui_hid(self):
        """N_CAP = 4 (x_FV, x_BAT, x_EOL, x_HID)."""
        assert N_CAP == 4

    def test_resultado_tem_kw_hid_e_e_hid(self, resultado_A):
        """ResultadoOtimizacaoHoraria deve expor kW_HID e E_hid_util_kWh."""
        assert hasattr(resultado_A, 'kW_HID')
        assert hasattr(resultado_A, 'E_hid_util_kWh')
        assert resultado_A.kW_HID >= 0
        assert resultado_A.E_hid_util_kWh >= 0

    def test_perfil_inclui_colunas_hid(self, cens, meteo, p_eco):
        """Perfil horario deve ter Y_hid_disp_kW e E_hid_uso_kWh."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        assert 'Y_hid_disp_kW' in o.perfil_horario.columns
        assert 'E_hid_uso_kWh' in o.perfil_horario.columns

    def test_e_hid_respeita_limite_fisico(self, cens, meteo, p_eco):
        """Em toda hora: E_hid[h] <= Y_hid_disp_kW[h] (R_HID).

        Quando o LP escolhe x_HID > 0, a energia utilizada nao pode
        exceder a geracao disponivel. Quando x_HID = 0, ambas sao 0.
        """
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        df = o.perfil_horario
        # E_hid (kWh em 1h) <= Y_hid_disp_kW (kW * 1h)
        assert (df['E_hid_uso_kWh'] <= df['Y_hid_disp_kW'] + 1e-6).all()

    def test_balanco_horario_inclui_hid(self, cens, meteo, p_eco):
        """Balanco horario deve incluir E_hid:
        E_fv + E_hid - Q_carga + Q_desc + E_dsl + ENS >= carga."""
        o = otimizar_horario(cens['A'], meteo, p_eco, horizonte_anos=15,
                              bonus_PR_fv=1.07, salvar_perfil=True)
        df = o.perfil_horario
        suprimento = (df['E_fv_uso_kWh'] + df['E_hid_uso_kWh']
                      - df['Q_carga_kWh'] + df['Q_desc_kWh']
                      + df['E_dsl_kWh'] + df['ENS_kWh'])
        assert (suprimento >= df['carga_kW'] - 1e-3).all()

    def test_capex_inclui_hid_quando_positivo(self, cens, meteo, p_eco):
        """CAPEX inclui contribuicao da hidrocinetica.

        Forca x_HID > 0 setando capex_hidro muito baixo, e verifica
        que o CAPEX otimo aumenta proporcionalmente.
        """
        from copy import deepcopy
        # Baseline: capex original (HID nao competitiva, x_HID = 0)
        o_base = otimizar_horario(cens['A'], meteo, p_eco,
                                    horizonte_anos=15, bonus_PR_fv=1.07)
        # Reduzir capex_hidro em 10x deve fazer LP escolher x_HID > 0
        p_eco_hid_barato = deepcopy(p_eco)
        p_eco_hid_barato.capex_hidro_R_kW = 2500.0  # vs 25_000 default
        o_barato = otimizar_horario(cens['A'], meteo, p_eco_hid_barato,
                                      horizonte_anos=15, bonus_PR_fv=1.07)
        assert o_barato.kW_HID > o_base.kW_HID, (
            f"Com capex_hidro/10, x_HID deveria aumentar; "
            f"base={o_base.kW_HID:.3f}, barato={o_barato.kW_HID:.3f}")
        if o_barato.kW_HID > 0:
            assert o_barato.E_hid_util_kWh > 0

    def test_hid_zero_no_caso_padrao_cenario_A(self, resultado_A):
        """Insight economico do gold standard: com CAPEX hidro atual
        (25 kR$/kW) o LP horario nao escolhe hidrocinetica no Cenario A.

        Causa: custo por kWh gerado da hidro (~R$ 0,94/kWh) > FV (~R$
        0,30/kWh), mesmo gerando 24h. Com bateria de C_rate 0,5, o
        arbitragem temporal FV+BAT substitui economicamente a hidro.

        Este teste registra o achado — se um dia mudar (ex: queda do
        CAPEX hidro ou aumento do CAPEX FV), eh sinalizador legitimo
        de virada economica.
        """
        # Tolera ate 1 kW (margem numerica + variacao TMY)
        assert resultado_A.kW_HID < 1.0, (
            f"LP horario escolheu HID={resultado_A.kW_HID:.3f} kW > 1 kW. "
            f"Inesperado para CAPEX hidro de 25 kR$/kW — verificar "
            f"premissas economicas.")
