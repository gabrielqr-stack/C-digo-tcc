"""
exergoeconomia.py — Analise exergoeconomica SPECO (Specific Exergy Costing,
Tsatsaronis & Bejan) do sistema hibrido com 5 fontes (FV + BAT + EOL +
HIDROCINETICA + diesel).

Calcula:
  - Custo por unidade de exergia c (R$/kWh_ex) para cada fonte
  - Custo da exergia destruida por componente
  - Fator exergoeconomico f e relativo de custo r
  - Eficiencia exergetica global
  - CAPEX e O&M anualizados (inclui hidrocinetica via capex_hidro_R_kW)

Custos exergeticos especificos das fontes:
  c_solar   = CAPEX_FV  anualizado / Ex_produto_FV_anual
  c_vento   = CAPEX_EOL anualizado / Ex_produto_EOL_anual
  c_hidro   = CAPEX_HID anualizado / Ex_produto_HID_anual
  c_bateria = CAPEX_BAT anualizado / Ex_bat_anual
  c_diesel  = (preco_diesel * consumo + CAPEX_motor) / Ex_motor

IMPORTANTE: `analisar_sistema` exige o kwarg `hidro=ModeloHidrocinetica`
para configs C15-C31 (com hidrocinetica). Sem o kwarg, a fonte
'Hidrocinetica' NAO e adicionada ao dict de fluxos (comportamento
defensivo). Cobertura: tests/test_hidrocinetica_pipeline.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from cenarios import Cenario
from configuracoes import get as get_config
from despacho import ResultadoDespacho
from fontes_renovaveis import (ModeloBateria, ModeloEolico,
                                ModeloFotovoltaico, ModeloGeradorDiesel,
                                ModeloHidrocinetica)


# ---------------------------------------------------------------------------
# Parametros exergoeconomicos
# ---------------------------------------------------------------------------
@dataclass
class ParametrosExergoEconomicos:
    """Parametros agregados do sistema hibrido (dossier Abril/2026)."""
    # Taxa de desconto REAL (Selic - IPCA ~= 7.4%)
    taxa_desconto_real: float = 0.074
    vida_projeto_anos: int = 25

    # CAPEX unitario (R$/W ou R$/kWh)
    capex_fv_R_Wp: float = 4.00          # FV off-grid completo, R$/Wp
    capex_eolica_R_kW: float = 12000.0   # Microeolica vertical R$/kW
    capex_bateria_R_kWh: float = 1500.0  # LFP instalada R$/kWh
    capex_diesel_R_kW: float = 2500.0    # Grupo gerador diesel nacional
    # Smart Free Stream / similar; R$/kW instalado incluindo turbina,
    # ancoragem, cabeamento submarino e BOS AC. Referencia: cotacoes
    # de fabricantes 2024-2026 + fator logistico.
    capex_hidro_R_kW: float = 25000.0    # Hidrocinetica fluvial R$/kW

    # O&M como fracao do CAPEX ao ano
    om_fv_pct: float = 0.015
    om_eolica_pct: float = 0.03
    om_bateria_pct: float = 0.01
    om_diesel_pct: float = 0.05
    om_diesel_R_hora: float = 2.50  # manutencao por hora de operacao
    om_hidro_pct: float = 0.025  # hidrocinetica: limpeza, anti-biofilme

    # Preco combustivel (R$/L) - dossier Abril 2026 Manaus
    preco_diesel_R_L: float = 9.00
    fator_exergia_diesel: float = 1.065  # phi ~ Ex/PCI

    # Custos ambientais (SPECO - externalidades)
    custo_CO2_R_ton: float = 200.0       # BR mercado voluntario
    custo_NOx_R_kg: float = 25.50
    custo_fuligem_R_kg: float = 50.00

    # Tarifa da rede (R$/kWh) - para comparacao
    # (o valor especifico vem do cenario.tarifa_R_kWh)

    # ------------------------------------------------------------------ #
    # MODO RIO NEGRO (flutuantes ribeirinhos a montante/jusante de Manaus)
    # ------------------------------------------------------------------ #
    # Quando ativado, aplica premio logistico sobre todos os CAPEX e adiciona
    # custo de estrutura flutuante por kWp. O preco do diesel ja entra
    # majorado por padrao via preco_diesel_R_L (faixa fluvial Rio Negro).
    fator_logistico_amazonia: float = 1.0    # 1.15 = +15% no CAPEX por frete
    capex_estrutura_flutuante_R_Wp: float = 0.0  # 0.40 R$/Wp para flutuantes

    # ------------------------------------------------------------------ #
    # CAPEX EFETIVOS (aplicados nos calculos)
    # ------------------------------------------------------------------ #
    @property
    def capex_fv_R_Wp_efetivo(self) -> float:
        return (self.capex_fv_R_Wp * self.fator_logistico_amazonia
                + self.capex_estrutura_flutuante_R_Wp)

    @property
    def capex_eolica_R_kW_efetivo(self) -> float:
        return self.capex_eolica_R_kW * self.fator_logistico_amazonia

    @property
    def capex_bateria_R_kWh_efetivo(self) -> float:
        return self.capex_bateria_R_kWh * self.fator_logistico_amazonia

    @property
    def capex_diesel_R_kW_efetivo(self) -> float:
        return self.capex_diesel_R_kW * self.fator_logistico_amazonia

    @property
    def capex_hidro_R_kW_efetivo(self) -> float:
        return self.capex_hidro_R_kW * self.fator_logistico_amazonia

    # ------------------------------------------------------------------ #
    # Construtor "modo Rio Negro" (flutuantes Manaus / Rio Negro)
    # ------------------------------------------------------------------ #
    @classmethod
    def modo_rio_negro(cls, **overrides) -> "ParametrosExergoEconomicos":
        """Defaults calibrados para flutuantes ribeirinhos no Rio Negro.

        Premissas:
          - Frete fluvial + transbordo: +15% no CAPEX (fator_logistico).
          - Estrutura flutuante (boia + ancoragem): +0.40 R$/Wp no FV.
          - Diesel transportado por barco: 11 R$/L (vs 9 na cidade).
          - O&M diesel: maior custo de hora-tecnica em area remota.
        """
        defaults = dict(
            fator_logistico_amazonia=1.15,
            capex_estrutura_flutuante_R_Wp=0.40,
            preco_diesel_R_L=11.00,
            om_diesel_R_hora=3.50,
        )
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class FluxoCustoFonte:
    nome: str
    capex_R: float
    crf: float                    # fator recuperacao capital
    capex_anualizado_R: float
    om_anual_R: float
    combustivel_anual_R: float
    ambiental_anual_R: float
    energia_util_kWh_ano: float
    exergia_util_kWh_ano: float
    custo_exergia_R_por_kWh: float


@dataclass
class AnaliseExergoEconomicaHibrido:
    cenario: str
    configuracao: str
    fontes: Dict[str, FluxoCustoFonte]
    capex_total_R: float
    anuidade_total_R: float
    om_total_R: float
    combustivel_total_R: float
    ambiental_total_R: float
    custo_anual_total_R: float
    LCOE_R_por_kWh: float
    custo_exergia_global_R_por_kWh: float
    eficiencia_exergetica_global: float
    co2_emitido_ton_ano: float
    # Indicador de viabilidade da eolica
    custo_marginal_eolico_R_kWh: float = 0.0   # c_ex da eolica
    custo_substituido_eolico_R_kWh: float = 0.0  # custo do kWh que a eolica substitui
    eolica_vantagem_R_kWh: float = 0.0         # positivo: eolica compensa
    eolica_viavel: bool = False                # True se eolica_vantagem > 0
    # Indicadores exergoeconomicos avancados (Etapa 2)
    fator_custo_por_componente: Dict[str, float] = field(default_factory=dict)
    taxa_destruicao_exergia_frac: Dict[str, float] = field(default_factory=dict)
    exergia_destruida_kW: Dict[str, float] = field(default_factory=dict)
    # Indicadores de confiabilidade (Etapa 3 — configs sem diesel)
    deficit_anual_kWh: float = 0.0
    indice_confiabilidade_pct: float = 100.0
    codigo_config: str = ""
    familia: int = 0
    # Demanda de carga anual (kWh/ano) — base para calculo de mix energetico
    energia_carga_kWh_ano: float = 0.0


# ---------------------------------------------------------------------------
# Funcoes utilitarias
# ---------------------------------------------------------------------------
def fator_recuperacao_capital(i: float, n: int) -> float:
    if i <= 0:
        return 1.0 / n
    return (i * (1 + i) ** n) / ((1 + i) ** n - 1)


def _fluxo_fv(fv: ModeloFotovoltaico, r: ResultadoDespacho,
              p: ParametrosExergoEconomicos) -> FluxoCustoFonte:
    capex = fv.pot_instalada_kWp * 1000.0 * p.capex_fv_R_Wp_efetivo
    crf = fator_recuperacao_capital(p.taxa_desconto_real, fv.vida_util_anos)
    anuidade = capex * crf
    om = capex * p.om_fv_pct
    # Energia util ja inclui energia que foi para bateria
    E_util = r.energia_fv_util_kWh
    # Exergia da eletricidade = 1.0 * E (eletricidade e exergia pura)
    Ex_util = E_util
    custo_total = anuidade + om
    c_ex = custo_total / Ex_util if Ex_util > 0 else 0.0
    return FluxoCustoFonte("FV", capex, crf, anuidade, om, 0.0, 0.0,
                           E_util, Ex_util, c_ex)


def _fluxo_eolica(eol: ModeloEolico, r: ResultadoDespacho,
                  p: ParametrosExergoEconomicos) -> FluxoCustoFonte:
    capex = eol.pot_nominal_kW * p.capex_eolica_R_kW_efetivo
    crf = fator_recuperacao_capital(p.taxa_desconto_real, eol.vida_util_anos)
    anuidade = capex * crf
    om = capex * p.om_eolica_pct
    E_util = r.energia_eol_util_kWh
    c_ex = (anuidade + om) / E_util if E_util > 0 else 0.0
    return FluxoCustoFonte("Eolica", capex, crf, anuidade, om, 0.0, 0.0,
                           E_util, E_util, c_ex)


def _fluxo_hidro(hid: ModeloHidrocinetica, r: ResultadoDespacho,
                  p: ParametrosExergoEconomicos) -> FluxoCustoFonte:
    """Fluxo SPECO da hidrocinetica.

    Estrutura analoga a FV/EOL: eletricidade gerada e exergia pura
    (1:1 com energia eletrica). CAPEX e O&M (~2.5% ao ano, incluindo
    limpeza anti-biofilme).
    """
    capex = hid.pot_nominal_kW * p.capex_hidro_R_kW_efetivo
    crf = fator_recuperacao_capital(p.taxa_desconto_real, hid.vida_util_anos)
    anuidade = capex * crf
    om = capex * p.om_hidro_pct
    E_util = r.energia_hidro_util_kWh
    c_ex = (anuidade + om) / E_util if E_util > 0 else 0.0
    return FluxoCustoFonte("Hidrocinetica", capex, crf, anuidade, om,
                            0.0, 0.0, E_util, E_util, c_ex)


def _fluxo_bateria(bat: ModeloBateria, r: ResultadoDespacho,
                   p: ParametrosExergoEconomicos) -> FluxoCustoFonte:
    capex = bat.capacidade_kWh * p.capex_bateria_R_kWh_efetivo
    crf = fator_recuperacao_capital(p.taxa_desconto_real, bat.vida_util_anos)
    anuidade = capex * crf
    om = capex * p.om_bateria_pct
    E_util = r.energia_bat_desc_kWh
    c_ex = (anuidade + om) / E_util if E_util > 0 else 0.0
    return FluxoCustoFonte("Bateria", capex, crf, anuidade, om, 0.0, 0.0,
                           E_util, E_util, c_ex)


def _fluxo_diesel(ger: ModeloGeradorDiesel, r: ResultadoDespacho,
                  p: ParametrosExergoEconomicos,
                  co2_g_kWh: float, nox_g_kWh: float,
                  fuligem_g_kWh: float) -> FluxoCustoFonte:
    capex = ger.pot_nominal_kW * p.capex_diesel_R_kW_efetivo
    crf = fator_recuperacao_capital(p.taxa_desconto_real, ger.vida_util_anos)
    anuidade = capex * crf
    om_fixo = capex * p.om_diesel_pct
    om_operacao = p.om_diesel_R_hora * r.horas_motor_ligado
    om = om_fixo + om_operacao
    comb = r.consumo_diesel_L_ano * p.preco_diesel_R_L
    E_util = r.energia_diesel_kWh
    # Custos ambientais
    m_CO2_ton = co2_g_kWh * E_util / 1e6
    m_NOx_kg = nox_g_kWh * E_util / 1000.0
    m_fuligem_kg = fuligem_g_kWh * E_util / 1000.0
    ambiental = (m_CO2_ton * p.custo_CO2_R_ton
                 + m_NOx_kg * p.custo_NOx_R_kg
                 + m_fuligem_kg * p.custo_fuligem_R_kg)
    custo_total = anuidade + om + comb + ambiental
    # Exergia: eletricidade gerada e exergia pura (1:1 com energia eletrica)
    Ex_util = E_util
    c_ex = custo_total / Ex_util if Ex_util > 0 else 0.0
    return FluxoCustoFonte("Diesel", capex, crf, anuidade, om, comb, ambiental,
                           E_util, Ex_util, c_ex)


# ---------------------------------------------------------------------------
# Analise consolidada
# ---------------------------------------------------------------------------
def analisar_sistema(
    r: ResultadoDespacho,
    cenario: Cenario,
    fv: ModeloFotovoltaico,
    eolica: ModeloEolico,
    bateria: ModeloBateria,
    diesel: ModeloGeradorDiesel,
    p: ParametrosExergoEconomicos,
    co2_g_kWh: float = 742.3,
    nox_g_kWh: float = 10.0,
    fuligem_g_kWh: float = 1.0,
    hidro: ModeloHidrocinetica = None,
) -> AnaliseExergoEconomicaHibrido:
    cfg = r.configuracao
    codigo_cfg = getattr(r, "codigo_config", "") or ""
    try:
        cfg_obj = get_config(codigo_cfg) if codigo_cfg else get_config(cfg)
    except KeyError:
        cfg_obj = None
    tem_fv = cfg_obj.tem_fv if cfg_obj else ("FV" in cfg)
    tem_eol = cfg_obj.tem_eolica if cfg_obj else ("EOL" in cfg)
    tem_bat = cfg_obj.tem_bateria if cfg_obj else ("BAT" in cfg)
    tem_diesel_cfg = cfg_obj.tem_diesel if cfg_obj else (cfg == "DIESEL" or "DIESEL" in cfg)
    tem_hid = cfg_obj.tem_hidro if cfg_obj else ("HID" in cfg)

    fontes: Dict[str, FluxoCustoFonte] = {}
    if tem_fv:
        fontes["FV"] = _fluxo_fv(fv, r, p)
    if tem_eol:
        fontes["Eolica"] = _fluxo_eolica(eolica, r, p)
    if tem_hid and hidro is not None:
        fontes["Hidrocinetica"] = _fluxo_hidro(hidro, r, p)
    if tem_bat:
        fontes["Bateria"] = _fluxo_bateria(bateria, r, p)
    if tem_diesel_cfg:
        fontes["Diesel"] = _fluxo_diesel(diesel, r, p, co2_g_kWh, nox_g_kWh, fuligem_g_kWh)

    capex_total = sum(f.capex_R for f in fontes.values())
    anuidade_total = sum(f.capex_anualizado_R for f in fontes.values())
    om_total = sum(f.om_anual_R for f in fontes.values())
    comb_total = sum(f.combustivel_anual_R for f in fontes.values())
    amb_total = sum(f.ambiental_anual_R for f in fontes.values())
    custo_anual = anuidade_total + om_total + comb_total + amb_total

    # Usa carga efetiva do despacho (respeita MODO_STRESS se ativo)
    energia_carga = r.energia_carga_kWh if r.energia_carga_kWh > 0 else cenario.consumo_anual_kWh
    deficit_kWh = getattr(r, "deficit_total_kWh", 0.0) or 0.0
    energia_entregue = max(energia_carga - deficit_kWh, 0.0)
    denom_LCOE = energia_entregue if energia_entregue > 0 else energia_carga
    LCOE = custo_anual / denom_LCOE if denom_LCOE > 0 else 0.0

    # Exergia total entregue a carga (eletricidade pura)
    ex_entregue = energia_entregue if energia_entregue > 0 else energia_carga
    c_ex_global = custo_anual / ex_entregue if ex_entregue > 0 else 0.0

    indice_conf = getattr(r, "indice_confiabilidade", 100.0)
    if indice_conf is None:
        indice_conf = 100.0 * (energia_entregue / energia_carga) if energia_carga > 0 else 100.0

    # Eficiencia exergetica global: Ex_produto / Ex_fuel (todas entradas)
    ex_fuel_fv = r.energia_fv_util_kWh + r.energia_fv_curtail_kWh
    ex_fuel_eol = r.energia_eol_util_kWh + r.energia_eol_curtail_kWh
    # Exergia do diesel = consumo * PCI * phi
    pci_diesel_kWh_L = 42.5e6 / 3.6e6 * 0.85  # ~10.03 kWh/L
    ex_fuel_diesel = r.consumo_diesel_L_ano * pci_diesel_kWh_L * p.fator_exergia_diesel
    ex_fuel_total = ex_fuel_fv + ex_fuel_eol + ex_fuel_diesel
    eta_ex_global = ex_entregue / ex_fuel_total if ex_fuel_total > 0 else 0.0

    co2_ton = co2_g_kWh * r.energia_diesel_kWh / 1e6

    # --- Indicador custo marginal da eolica ---
    c_eol = 0.0
    c_sub = 0.0
    eol_viavel = False
    if "Eolica" in fontes and fontes["Eolica"].energia_util_kWh_ano > 0:
        c_eol = fontes["Eolica"].custo_exergia_R_por_kWh
        # Referencia: custo por kWh que a eolica esta substituindo.
        # Conservadoramente, usa o c_ex do diesel (que seria acionado na
        # ausencia da eolica em horas de baixo sol/noite).
        if "Diesel" in fontes and fontes["Diesel"].energia_util_kWh_ano > 0:
            c_sub = fontes["Diesel"].custo_exergia_R_por_kWh
        elif "FV" in fontes and fontes["FV"].energia_util_kWh_ano > 0:
            c_sub = fontes["FV"].custo_exergia_R_por_kWh
        eol_viavel = c_sub > 0 and c_eol < c_sub

    # --- Indicadores exergoeconomicos avancados (f_k e taxa de destruicao) ---
    fator_custo = {}
    taxa_destr_frac = {}
    ex_destruida_kW = {}
    # Exergia de entrada por fonte em kW medio
    horas_ano = 8760.0
    ex_in_map = {
        "FV": (r.energia_fv_util_kWh + r.energia_fv_curtail_kWh) / horas_ano,
        "Eolica": (r.energia_eol_util_kWh + r.energia_eol_curtail_kWh) / horas_ano,
        "Bateria": r.energia_bat_carga_kWh / horas_ano,
        "Diesel": (r.consumo_diesel_L_ano * 10.03 * p.fator_exergia_diesel) / horas_ano,
    }
    ex_out_map = {
        "FV": r.energia_fv_util_kWh / horas_ano,
        "Eolica": r.energia_eol_util_kWh / horas_ano,
        "Bateria": r.energia_bat_desc_kWh / horas_ano,
        "Diesel": r.energia_diesel_kWh / horas_ano,
    }
    for nome, f in fontes.items():
        # f_k = CAPEX_anualizado / (CAPEX_anualizado + O&M + combustivel + ambiental)
        denom = f.capex_anualizado_R + f.om_anual_R + f.combustivel_anual_R + f.ambiental_anual_R
        fator_custo[nome] = (f.capex_anualizado_R / denom) if denom > 0 else 0.0
        # Destruicao de exergia = entrada - saida (kW)
        ex_in = ex_in_map.get(nome, 0.0)
        ex_out = ex_out_map.get(nome, 0.0)
        destr = max(ex_in - ex_out, 0.0)
        ex_destruida_kW[nome] = destr
        taxa_destr_frac[nome] = (destr / ex_in) if ex_in > 0 else 0.0

    return AnaliseExergoEconomicaHibrido(
        cenario=cenario.codigo,
        configuracao=cfg,
        fontes=fontes,
        capex_total_R=capex_total,
        anuidade_total_R=anuidade_total,
        om_total_R=om_total,
        combustivel_total_R=comb_total,
        ambiental_total_R=amb_total,
        custo_anual_total_R=custo_anual,
        LCOE_R_por_kWh=LCOE,
        custo_exergia_global_R_por_kWh=c_ex_global,
        eficiencia_exergetica_global=eta_ex_global,
        co2_emitido_ton_ano=co2_ton,
        custo_marginal_eolico_R_kWh=c_eol,
        custo_substituido_eolico_R_kWh=c_sub,
        eolica_vantagem_R_kWh=(c_sub - c_eol) if c_eol > 0 else 0.0,
        eolica_viavel=eol_viavel,
        fator_custo_por_componente=fator_custo,
        taxa_destruicao_exergia_frac=taxa_destr_frac,
        exergia_destruida_kW=ex_destruida_kW,
        deficit_anual_kWh=deficit_kWh,
        indice_confiabilidade_pct=indice_conf,
        codigo_config=codigo_cfg,
        familia=(cfg_obj.familia if cfg_obj else 0),
        energia_carga_kWh_ano=energia_carga,
    )


if __name__ == "__main__":
    from cenarios import construir_cenarios
    from despacho import CONFIGURACOES, construir_sistema_padrao, simular_despacho
    from meteorologia import gerar_tmy_manaus
    # ModeloBateria ja importado no topo do modulo

    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    p = ParametrosExergoEconomicos()

    for cod in ["A", "B", "C"]:
        cen = cenarios[cod]
        sys = construir_sistema_padrao(cen, bsfc_g_kWh=218.4)
        print(f"\n=== Cenario {cod} — {cen.nome} ===")
        for cfg in CONFIGURACOES:
            bat = ModeloBateria(capacidade_kWh=sys["bateria"].capacidade_kWh)
            r = simular_despacho(cfg, cen, meteo, sys["fv"], sys["eolica"], bat,
                                  sys["diesel"], hidro=sys.get("hidro"))
            a = analisar_sistema(r, cen, sys["fv"], sys["eolica"], bat,
                                  sys["diesel"], p, hidro=sys.get("hidro"))
            print(f"  {cfg:30s} CAPEX=R${a.capex_total_R/1000:6.0f}k | "
                  f"custo_ano=R${a.custo_anual_total_R:8.0f} | "
                  f"LCOE=R${a.LCOE_R_por_kWh:.2f}/kWh | "
                  f"CO2={a.co2_emitido_ton_ano:5.2f} t/ano")
