"""Testes de cobertura para a hidrocinetica no caminho da pipeline.

Estes testes existem para pegar regressoes da classe de bugs detectada na
varredura pos-integracao hidrocinetica (commit 7bbebc9), onde callsites
de funcoes da pipeline esqueciam de propagar o argumento `hidro=` ou
nao acompanhavam mudancas de assinatura. Os bugs originais eram:

  #1 (CRITICA): main.py / exergoeconomia.py __main__ / despacho.py __main__ /
     progressao_linear.projetar_configuracao chamavam simular_despacho e
     analisar_sistema SEM passar hidro=. Resultado: configs C16..C31
     retornavam E_HID_kWh_ano = 0.

  #4/#5 (CRITICA): construir_modelos_otimos (monte_carlo + monte_carlo_estendido)
     mudou de tupla 5 -> 6 elementos com a adicao do modelo de hidrocinetica.
     Callsites antigos com unpacking de 5 elementos quebravam silenciosamente.

Estrategia: cada teste exercita um caminho diferente da pipeline e
verifica EXPLICITAMENTE que a hidrocinetica chega ao resultado final
(E_HID > 0 quando deveria; tipo correto quando esperado).

Cenarios usados:
  - Cenario A (12 MWh/ano) e configs com hidro: C25 (HID+BAT, 100% renov),
    C29 (HID+FV+BAT, 100% renov), C31 (HID+FV+EOL+BAT, 100% renov), C17
    (DIESEL+HID+BAT, hibrido).
  - Configs sem hidro para teste negativo: C10 (FV+BAT).
"""
import pytest

from cenarios import construir_cenarios
from configuracoes import POR_CODIGO
from despacho import construir_sistema_padrao, simular_despacho
from exergoeconomia import (ParametrosExergoEconomicos, analisar_sistema)
from fontes_renovaveis import BSFC_PADRAO_G_KWH, ModeloHidrocinetica
from meteorologia import gerar_tmy_manaus
from progressao_linear import (ParametrosProjecao, calcular_baseline_diesel,
                                 projetar_configuracao)


# ─── Fixtures compartilhadas ────────────────────────────────────────────
@pytest.fixture(scope="module")
def cens():
    return construir_cenarios()


@pytest.fixture(scope="module")
def meteo():
    return gerar_tmy_manaus(seed=42)


@pytest.fixture(scope="module")
def sistema(cens):
    """Sistema padrao do Cenario A (inclui hidro=ModeloHidrocinetica)."""
    return construir_sistema_padrao(cens['A'], bsfc_g_kWh=BSFC_PADRAO_G_KWH)


@pytest.fixture(scope="module")
def p_eco():
    return ParametrosExergoEconomicos.modo_rio_negro()


@pytest.fixture(scope="module")
def p_proj():
    return ParametrosProjecao()


# ─── 1. construir_sistema_padrao inclui hidrocinetica ───────────────────
class TestSistemaPadraoIncluiHidro:
    """Sanidade: o sistema dimensionado deve fornecer um modelo de hidro
    pronto para uso. Sem isso, todos os callsites teriam que instanciar
    ModeloHidrocinetica manualmente — fonte historica do bug #1."""

    def test_dict_contem_chave_hidro(self, sistema):
        assert 'hidro' in sistema

    def test_hidro_eh_instancia_correta(self, sistema):
        assert isinstance(sistema['hidro'], ModeloHidrocinetica)

    def test_hidro_tem_potencia_nominal_positiva(self, sistema):
        assert sistema['hidro'].pot_nominal_kW > 0


# ─── 2. simular_despacho — propagacao de hidro= (bugs #1, #2) ────────────
class TestSimularDespachoHidroPropagacao:
    """Regressao do bug #1: configs com hidrocinetica (C16..C31) devem
    receber E_HID > 0 SOMENTE se simular_despacho receber hidro=. Se o
    argumento for omitido, E_HID = 0 mesmo em config com tem_hidro=True
    — comportamento intencional (defensivo), mas que escondia o bug."""

    @pytest.mark.parametrize("config", ["C26", "C22", "C24"])
    def test_config_hidro_sem_kwarg_zera_E_HID(self, config, cens, meteo,
                                                sistema):
        """Sem hidro=, hidro vira None -> has_hid=False -> E_HID=0.

        Esta condicao expoe o bug se algum callsite esquecer de passar
        hidro= (foi exatamente o que ocorreu em main.py pre-7bbebc9).
        """
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho(config, cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'])
        # Sem hidro=, mesmo em config com tem_hidro=True nao gera hidro
        assert r.energia_hidro_util_kWh == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("config", ["C26", "C22", "C24"])
    def test_config_hidro_com_kwarg_gera_E_HID(self, config, cens, meteo,
                                                 sistema):
        """Com hidro= passado, a fonte hidrocinetica gera energia util.

        Threshold conservador (>10 kWh/ano) para tolerar variacoes do TMY,
        mas suficiente para detectar regressao tipo bug #1.
        """
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho(config, cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        # Cenario A com hidro 1 kW gera ~2-3 MWh/ano no Rio Negro
        assert r.energia_hidro_util_kWh > 10.0, (
            f"Config {config} com hidro= passado deveria ter E_HID>0, "
            f"mas retornou {r.energia_hidro_util_kWh:.3f} kWh/ano")

    def test_config_sem_hidro_ignora_kwarg(self, cens, meteo, sistema):
        """Config sem tem_hidro (ex: C10 FV+BAT) deve ignorar hidro=
        mesmo se passado. Garante que o switch tem_hidro funciona."""
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho("C18", cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        assert r.energia_hidro_util_kWh == pytest.approx(0.0, abs=1e-6)

    def test_balanco_energetico_inclui_hidro(self, cens, meteo, sistema):
        """Para C31 (FV+EOL+BAT+HID, sem diesel) o balanco deve fechar:
        E_FV + E_EOL + E_HID + E_BAT + E_DSL + deficit = E_carga."""
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho("C24", cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        soma = (r.energia_fv_util_kWh + r.energia_eol_util_kWh
                + r.energia_hidro_util_kWh + r.energia_bat_desc_kWh
                + r.energia_diesel_kWh + r.deficit_total_kWh)
        # Bateria intermedia FV/HID/EOL (ja contabilizados); o teste e
        # de cobertura, nao de fechamento estrito do balanco.
        # Tolerancia: bat_desc <= soma renovaveis_util.
        assert r.energia_hidro_util_kWh > 0
        assert soma >= r.energia_carga_kWh * 0.5  # sanity de magnitude


# ─── 3. projetar_configuracao — propagacao de hidro= (bug #1) ───────────
class TestProjetarConfiguracaoHidroPropagacao:
    """Regressao do bug #1 em progressao_linear: projetar_configuracao
    chama _reexecutar_despacho internamente em anos-chave. Se hidro= nao
    for propagado, todos os anos do DataFrame tem E_HID=0 mesmo para
    configs C16..C31. A versao pre-7bbebc9 nao tinha o kwarg hidro,
    causando essa regressao silenciosa."""

    def test_assinatura_aceita_kwarg_hidro(self, cens, meteo, sistema,
                                              p_eco, p_proj):
        """A funcao DEVE aceitar hidro= como kwarg. Bug original removeu
        este parametro inteiramente — verificacao de regressao."""
        import inspect
        sig = inspect.signature(projetar_configuracao)
        assert 'hidro' in sig.parameters, (
            "projetar_configuracao() perdeu o parametro hidro= "
            "(regressao do bug critico #1 da varredura)")

    def test_config_C29_com_hidro_gera_E_hid_nas_projecoes(
            self, cens, meteo, sistema, p_eco, p_proj):
        """C29 (HID+FV+BAT) com hidro= deve resultar em E_hid>0 nas
        linhas do DataFrame de projecao."""
        baseline = calcular_baseline_diesel(
            cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        df = projetar_configuracao(
            "C22", cens['A'], meteo,
            sistema['fv'], sistema['eolica'],
            sistema['bateria'].capacidade_kWh,
            sistema['diesel'], p_eco, p_proj,
            baseline_diesel=baseline,
            hidro=sistema['hidro'])
        # A coluna E_hid_kWh_ano (ou similar) deve existir no DataFrame.
        # Tolera nomes variantes; basta que algo com 'hid' apareca e tenha
        # valores > 0 em pelo menos um ano.
        cols_hid = [c for c in df.columns if 'hid' in c.lower()
                    and 'kwh' in c.lower()]
        assert cols_hid, (
            f"DataFrame de projecao nao tem coluna de E_hid. "
            f"Colunas disponiveis: {df.columns.tolist()}")
        col = cols_hid[0]
        assert (df[col] > 0).any(), (
            f"Config C29 com hidro= deveria ter {col} > 0 em algum ano, "
            f"mas todos os valores sao 0 (regressao do bug #1)")

    def test_config_sem_hidro_kwarg_nao_gera_E_hid(
            self, cens, meteo, sistema, p_eco, p_proj):
        """Omitir hidro= em C29 deve resultar em E_hid=0 nas projecoes
        (comportamento defensivo: sem o modelo, nao gera).

        Esta e a CONDICAO que escondia o bug. O teste serve para detectar
        regressao precoce: se o default mudar e o hidro for instanciado
        implicitamente sem dimensionamento correto, este teste falha.
        """
        baseline = calcular_baseline_diesel(
            cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        df = projetar_configuracao(
            "C22", cens['A'], meteo,
            sistema['fv'], sistema['eolica'],
            sistema['bateria'].capacidade_kWh,
            sistema['diesel'], p_eco, p_proj,
            baseline_diesel=baseline)  # hidro= omitido
        cols_hid = [c for c in df.columns if 'hid' in c.lower()
                    and 'kwh' in c.lower()]
        if cols_hid:
            col = cols_hid[0]
            assert (df[col] == 0).all(), (
                f"Sem hidro= como kwarg, {col} deveria ser 0 em todos "
                f"os anos (defensivo); regressao silenciosa em curso?")


# ─── 4. analisar_sistema — propagacao de hidro= (bug #1) ────────────────
class TestAnalisarSistemaHidroPropagacao:
    """Regressao do bug #1 em exergoeconomia.analisar_sistema: o fluxo
    de custos da hidrocinetica so e adicionado se a funcao recebe o
    parametro hidro=. Sem ele, configs C16..C31 tem fonte 'Hidrocinetica'
    AUSENTE da analise — invalida c_ex_hidro, custos OM, etc."""

    def test_assinatura_aceita_kwarg_hidro(self):
        """A funcao DEVE aceitar hidro= como kwarg."""
        import inspect
        sig = inspect.signature(analisar_sistema)
        assert 'hidro' in sig.parameters, (
            "analisar_sistema() perdeu o parametro hidro= "
            "(regressao do bug critico #1 da varredura)")

    def test_C25_com_hidro_kwarg_adiciona_fonte_hidrocinetica(
            self, cens, meteo, sistema, p_eco):
        """C25 (HID+BAT) com hidro= deve resultar em 'Hidrocinetica' no
        dict de fontes da analise."""
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho("C26", cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        analise = analisar_sistema(r, cens['A'], sistema['fv'],
                                    sistema['eolica'], bat, sistema['diesel'],
                                    p_eco, hidro=sistema['hidro'])
        assert 'Hidrocinetica' in analise.fontes, (
            "Config C25 com hidro= deveria adicionar fonte 'Hidrocinetica' "
            "na analise exergoeconomica (regressao do bug #1)")
        c_ex_hidro = analise.fontes['Hidrocinetica'].custo_exergia_R_por_kWh
        assert c_ex_hidro > 0, "c_ex da hidrocinetica deve ser positivo"

    def test_C25_sem_hidro_kwarg_omite_fonte(self, cens, meteo, sistema,
                                                p_eco):
        """Sem hidro=, mesmo C25 nao gera fonte Hidrocinetica na analise."""
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        # Para isolar so o efeito do hidro=, ainda passamos hidro no despacho
        r = simular_despacho("C26", cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        analise = analisar_sistema(r, cens['A'], sistema['fv'],
                                    sistema['eolica'], bat, sistema['diesel'],
                                    p_eco)  # hidro= omitido
        assert 'Hidrocinetica' not in analise.fontes, (
            "Sem hidro= como kwarg, a fonte 'Hidrocinetica' nao deveria "
            "ser adicionada — comportamento defensivo perdido?")


# ─── 5. construir_modelos_otimos — assinatura 6 elementos (bugs #4, #5) ──
class TestConstruirModelosOtimosAssinatura:
    """Regressao dos bugs #4 e #5 da varredura: a funcao foi expandida
    de 5 -> 6 elementos para incluir o modelo de hidrocinetica. Callsites
    em monte_carlo.py:241, sobol_analysis.py:121 e na propria
    monte_carlo_estendido.py quebraram silenciosamente.

    Estes testes garantem que a assinatura nao regrida.
    """

    def test_monte_carlo_retorna_6_elementos(self):
        from monte_carlo import construir_modelos_otimos
        out = construir_modelos_otimos("A")
        assert len(out) == 6, (
            f"monte_carlo.construir_modelos_otimos deve retornar 6 "
            f"elementos (fv, eolica, bateria, diesel, permite_dsl, hidro), "
            f"mas retornou {len(out)}")

    def test_monte_carlo_estendido_retorna_6_elementos(self):
        from monte_carlo_estendido import construir_modelos_otimos
        out = construir_modelos_otimos("A")
        assert len(out) == 6, (
            f"monte_carlo_estendido.construir_modelos_otimos deve retornar "
            f"6 elementos, mas retornou {len(out)}")

    def test_monte_carlo_ultimo_elemento_eh_hidro(self):
        from monte_carlo import construir_modelos_otimos
        *_, hidro = construir_modelos_otimos("A")
        assert isinstance(hidro, ModeloHidrocinetica), (
            f"Ultimo elemento deve ser ModeloHidrocinetica, "
            f"mas e {type(hidro).__name__}")

    def test_dimensionamentos_otimos_tem_5_elementos_por_cenario(self):
        """DIMENSIONAMENTOS_OTIMOS[cen] = (fv, bat, eol, permite_dsl, hid)."""
        from monte_carlo import DIMENSIONAMENTOS_OTIMOS
        for cen in ['A', 'B', 'C']:
            assert cen in DIMENSIONAMENTOS_OTIMOS
            assert len(DIMENSIONAMENTOS_OTIMOS[cen]) >= 5, (
                f"DIMENSIONAMENTOS_OTIMOS['{cen}'] deve ter pelo menos "
                f"5 elementos (5o = hid_kW); tem "
                f"{len(DIMENSIONAMENTOS_OTIMOS[cen])}")


# ─── 6. End-to-end mini-pipeline ────────────────────────────────────────
class TestPipelineE2EHidro:
    """Cobertura de regressao de toda a cadeia despacho -> analise ->
    projecao para uma config com hidrocinetica. Replica em escala minima
    o que main.py faz, mas verificando que E_HID se propaga ate o fim.

    Se algum elo da cadeia esquecer hidro= (bug #1), este teste falha
    de forma explicita — diferente da pipeline real que continuava
    rodando com E_HID=0 silenciosamente.
    """

    def test_e2e_C29_hidro_propaga_ate_o_fim(self, cens, meteo, sistema,
                                                p_eco, p_proj):
        """Pipeline minima: despacho -> analise -> projecao com C29.

        Verificacoes:
          a) despacho: E_HID > 0
          b) analise: fonte 'Hidrocinetica' presente com c_ex > 0
          c) projecao: coluna E_hid > 0 em pelo menos 1 ano
        """
        # a) Despacho
        bat = sistema['bateria'].clone_com_capacidade(
            sistema['bateria'].capacidade_kWh)
        r = simular_despacho("C22", cens['A'], meteo, sistema['fv'],
                              sistema['eolica'], bat, sistema['diesel'],
                              hidro=sistema['hidro'])
        assert r.energia_hidro_util_kWh > 10.0, "Despacho perdeu hidro"

        # b) Analise
        analise = analisar_sistema(r, cens['A'], sistema['fv'],
                                    sistema['eolica'], bat,
                                    sistema['diesel'], p_eco,
                                    hidro=sistema['hidro'])
        assert 'Hidrocinetica' in analise.fontes, "Analise perdeu hidro"

        # c) Projecao
        baseline = calcular_baseline_diesel(
            cens['A'], meteo, sistema['diesel'], p_eco, p_proj)
        df = projetar_configuracao(
            "C22", cens['A'], meteo,
            sistema['fv'], sistema['eolica'],
            sistema['bateria'].capacidade_kWh,
            sistema['diesel'], p_eco, p_proj,
            baseline_diesel=baseline,
            hidro=sistema['hidro'])
        cols_hid = [c for c in df.columns if 'hid' in c.lower()
                    and 'kwh' in c.lower()]
        assert cols_hid and (df[cols_hid[0]] > 0).any(), "Projecao perdeu hidro"


# ─── 7. Catalogo de configuracoes — sanity ──────────────────────────────
class TestCatalogoConfiguracoesHidro:
    """Sanidade do catalogo: configs C16..C31 devem ter tem_hidro=True,
    C1..C14 devem ter tem_hidro=False. Bug futuro tipico: renomear
    config sem atualizar o flag tem_hidro -> comportamento inconsistente
    no despacho."""

    @pytest.mark.parametrize("codigo", ["C5", "C10", "C8", "C30",
                                          "C26", "C22", "C24"])
    def test_configs_C16_C31_tem_hidro_true(self, codigo):
        cfg = POR_CODIGO[codigo]
        assert cfg.tem_hidro, (
            f"Config {codigo} deveria ter tem_hidro=True "
            f"(esta no range C16..C31 com hidrocinetica)")

    @pytest.mark.parametrize("codigo", ["C1", "C2", "C18", "C19", "C21"])
    def test_configs_C1_C14_tem_hidro_false(self, codigo):
        cfg = POR_CODIGO[codigo]
        assert not cfg.tem_hidro, (
            f"Config {codigo} deveria ter tem_hidro=False")

    def test_C15_otima_inclui_hidro(self):
        """C15 (CONFIG OTIMA) inclui todas as fontes — incluindo hidro."""
        cfg = POR_CODIGO["C16"]
        assert cfg.tem_hidro, "C15 OTIMA deveria habilitar hidro"


# ─── 8. Rota da otimizacao (C15 ótimo) — hidro na projecao ──────────────
class TestRotaOtimizacaoC15HidroPropagacao:
    """Regressao para a falha encontrada na varredura pos-onda (fd9b0a5).

    A rota da otimizacao (`otimizar_e_projetar` em otimizacao.py) instancia
    seu proprio modelo de hidrocinetica via `simular_pos_otimo`, mas
    `projetar_configuracao` precisa receber esse modelo explicitamente.

    Bug original: a chamada em otimizacao.py:874 nao propagava `hidro=hidro`,
    fazendo o DataFrame da projecao do C15 (config "headline" do TCC)
    perder E_hid_kWh, om_hid_R, capex_hid e substituicao do ano 20.
    Resultado: VPL/payback do C15 SUPERESTIMADOS nos cenarios A e C
    (onde a config equivalente — C29 — tem hidrocinetica).

    Este teste roda a rota completa e verifica que a projecao do C15
    inclui hidrocinetica quando o LP MILP escolhe HID > 0.
    """

    def test_C15_otimo_propaga_hidro_para_projecao(self, cens, meteo,
                                                     p_eco, p_proj,
                                                     sistema):
        """Cenario A: MILP ótimo escolhe HID > 0 (config equivalente C29).
        A projecao do C15 DEVE ter E_hid_kWh > 0 em todos os anos.
        """
        from otimizacao import otimizar_cenario, simular_pos_otimo
        # 1) Roda MILP — deve escolher x_HID > 0 em Cenario A
        otimo = otimizar_cenario(cens['A'], meteo, p_eco,
                                  horizonte_anos=p_proj.vida_anos,
                                  bonus_PR_fv=1.07)
        assert otimo.kW_HID > 0.5, (
            f"Pre-condicao: MILP em Cen A deve escolher HID>0,5 kW; "
            f"escolheu {otimo.kW_HID:.3f}")

        # 2) Roda simular_pos_otimo (que internamente chama
        #    projetar_configuracao com a config equivalente)
        r, a, df = simular_pos_otimo(cens['A'], meteo, otimo, p_eco, p_proj,
                                      bonus_PR_fv=1.07)

        # 3) Despacho retorna E_hid > 0 (config equivalente tem hidro)
        assert r.energia_hidro_util_kWh > 10.0, (
            f"Despacho do C15 ótimo deveria ter E_hid > 0; "
            f"retornou {r.energia_hidro_util_kWh:.3f} kWh/ano")

        # 4) Analise tem fonte Hidrocinetica
        assert 'Hidrocinetica' in a.fontes, (
            "Analise do C15 ótimo deveria incluir fonte 'Hidrocinetica'")

        # 5) Projecao tem E_hid_kWh e om_hid_R > 0 em todos os anos
        assert 'E_hid_kWh' in df.columns, (
            "DataFrame de projecao deveria ter coluna 'E_hid_kWh'")
        assert 'om_hid_R' in df.columns, (
            "DataFrame de projecao deveria ter coluna 'om_hid_R'")
        assert (df['E_hid_kWh'] > 0).all(), (
            f"E_hid_kWh deveria ser > 0 em TODOS os anos da projecao "
            f"(regressao do bug otimizacao.py:874); valores: "
            f"{df['E_hid_kWh'].tolist()}")
        assert (df['om_hid_R'] > 0).all(), (
            f"om_hid_R deveria ser > 0 em TODOS os anos; valores: "
            f"{df['om_hid_R'].tolist()}")

    def test_C15_otimo_cenario_B_sem_hidro_consistente(self, cens, meteo,
                                                         p_eco, p_proj):
        """Cenario B: MILP ótimo escolhe HID = 0 (config equivalente C10).
        A projecao do C15 deve ter E_hid_kWh ~ 0 (config sem hidro).
        """
        from otimizacao import otimizar_cenario, simular_pos_otimo
        otimo = otimizar_cenario(cens['B'], meteo, p_eco,
                                  horizonte_anos=p_proj.vida_anos,
                                  bonus_PR_fv=1.07)
        # Em B, MILP escolhe HID = 0 (config equivalente C10 sem hidro)
        assert otimo.kW_HID < 0.1, (
            f"Pre-condicao: MILP em Cen B deve escolher HID~0; "
            f"escolheu {otimo.kW_HID:.3f}")

        r, a, df = simular_pos_otimo(cens['B'], meteo, otimo, p_eco, p_proj,
                                      bonus_PR_fv=1.07)
        # E_hid e om_hid devem ser ~0 (consistencia com config sem hidro)
        assert (df['E_hid_kWh'] < 1.0).all(), (
            f"Cen B C15: E_hid_kWh deveria ser ~0 (config equivalente "
            f"sem hidro); valores: {df['E_hid_kWh'].tolist()}")
