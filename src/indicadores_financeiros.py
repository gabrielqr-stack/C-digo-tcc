"""
indicadores_financeiros.py — TIR, IBC, status financeiro e receita de carbono.

Complementa progressao_linear.py com indicadores classicos de engenharia
economica que normalmente sao cobrados em bancas de TCC:

  - TIR (Taxa Interna de Retorno) via bisseção:
        encontra r tal que NPV(r) = 0
  - IBC (Indice Beneficio-Custo) = VP(beneficios) / CAPEX
  - Status financeiro categorico: Viavel / Marginal / Inviavel
  - Receita de carbono: monetizacao do CO2 evitado (mercado regulado)

O custo SOCIAL do CO2 (em p_eco.custo_CO2_R_ton) penaliza emissoes na
funcao objetivo (interno). A receita de carbono e um mecanismo EXTERNO
distinto: representa creditos transacionaveis em mercados regulados
(BR-MRR pos-2027, EU-ETS, voluntario VCS). Em geral pode-se ter os dois
simultaneamente — sao instrumentos com naturezas diferentes — mas e
comum, em apresentacoes academicas, desabilitar o custo social e usar
apenas o preco de mercado para evitar dupla contagem.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class IndicadoresFinanceiros:
    """Conjunto completo de indicadores financeiros de um projeto."""
    VPL_R: float
    TIR_aa: Optional[float]           # None se nao convergir (fluxos sem inversao)
    IBC: Optional[float]              # None se CAPEX = 0
    payback_simples_anos: Optional[float]
    payback_descontado_anos: Optional[float]
    horizonte_anos: int
    CAPEX_R: float
    status: str                       # Viavel / Marginal / Inviavel


def calcular_tir(fluxos_caixa: List[float], precisao: float = 1e-6,
                 max_iter: int = 200) -> Optional[float]:
    """Taxa Interna de Retorno via bisseção.

    A TIR e a taxa r tal que NPV(r) = sum_{t=0..N} CF_t / (1+r)^t = 0.
    Convencao: fluxos_caixa[0] e o investimento inicial (negativo); fluxos
    subsequentes sao os retornos anuais.

    Parameters
    ----------
    fluxos_caixa : list of float
        Fluxos do ano 0 (CAPEX, negativo) ao ano N. Deve haver pelo menos
        uma inversao de sinal para que a TIR exista.
    precisao : float, default 1e-6
        Tolerancia para convergencia.
    max_iter : int, default 200
        Numero maximo de iteracoes do bisseção.

    Returns
    -------
    float or None
        TIR em fracao decimal (0.15 = 15% a.a.), ou None se nao convergir.
    """
    if not fluxos_caixa or len(fluxos_caixa) < 2:
        return None
    fluxos = np.asarray(fluxos_caixa, dtype=float)
    if np.all(fluxos >= 0) or np.all(fluxos <= 0):
        return None  # sem inversao de sinal — TIR nao existe

    def npv(r: float) -> float:
        anos = np.arange(len(fluxos))
        return float(np.sum(fluxos / (1.0 + r) ** anos))

    # bisseção entre -0.99 (quase perda total) e +5.0 (500%)
    lo, hi = -0.99, 5.0
    n_lo, n_hi = npv(lo), npv(hi)
    if n_lo * n_hi > 0:
        # mesmo sinal nos extremos — busca expandida
        for r_test in [10.0, 50.0, 100.0]:
            if npv(r_test) * n_lo < 0:
                hi = r_test
                break
        else:
            return None

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        n_mid = npv(mid)
        if abs(n_mid) < precisao:
            return mid
        if n_mid * n_lo < 0:
            hi = mid
        else:
            lo = mid
            n_lo = n_mid
    return (lo + hi) / 2.0


def calcular_ibc(fluxos_beneficio: List[float], taxa_desconto: float,
                 capex: float) -> Optional[float]:
    """Indice Beneficio-Custo (IBC).

    IBC = VP(beneficios) / CAPEX = sum_{t=1..N} B_t/(1+r)^t / CAPEX.

    Interpretacao:
      IBC > 1 → projeto viavel (gera mais valor que o investido)
      IBC = 1 → break-even em termos de NPV
      IBC < 1 → projeto destroi valor

    Parameters
    ----------
    fluxos_beneficio : list of float
        Beneficios anuais a partir do ano 1 (sem CAPEX inicial).
    taxa_desconto : float
        Taxa de desconto real anual (fracao decimal).
    capex : float
        Investimento inicial.

    Returns
    -------
    float or None
        IBC, ou None se CAPEX <= 0.
    """
    if capex <= 0:
        return None
    vp_beneficios = sum(
        bt / (1.0 + taxa_desconto) ** (t + 1)
        for t, bt in enumerate(fluxos_beneficio)
    )
    return vp_beneficios / capex


def classificar_status_financeiro(
    vpl: float,
    payback_descontado: Optional[float],
    payback_simples: Optional[float],
    horizonte_anos: int,
    confiabilidade_pct: Optional[float] = None,
    confiabilidade_min_pct: float = 99.0,
) -> str:
    """Classifica o projeto em Viavel / Marginal / Inviavel.

    Criterios:
      * Inviavel por confiabilidade: confiabilidade_pct < confiabilidade_min_pct
        (sistema nao atende a demanda - bloqueia VPL inflado por falha).
      * Viavel:   VPL > 0 AND payback_descontado <= horizonte
                  AND confiabilidade >= confiabilidade_min_pct
      * Marginal: payback_simples <= horizonte AND payback_desc > horizonte
      * Inviavel: caso contrario

    O parametro confiabilidade_pct e opcional para retrocompatibilidade.
    """
    # Confiabilidade abaixo do minimo -> Inviavel (mesmo com VPL alto)
    if (confiabilidade_pct is not None
            and confiabilidade_pct < confiabilidade_min_pct):
        return "Inviavel"
    if vpl > 0 and payback_descontado is not None and payback_descontado <= horizonte_anos:
        return "Viavel"
    if (payback_simples is not None and payback_simples <= horizonte_anos
            and (payback_descontado is None or payback_descontado > horizonte_anos)):
        return "Marginal"
    return "Inviavel"


def receita_carbono_anual_R(
    co2_evitado_ton_ano: float,
    preco_credito_R_ton: float,
) -> float:
    """Monetizacao do CO2 evitado em mercado de creditos de carbono.

    Parameters
    ----------
    co2_evitado_ton_ano : float
        Toneladas de CO2-eq evitadas por ano (vs baseline diesel).
    preco_credito_R_ton : float
        Preco do credito de carbono em R$/ton CO2. Referencias 2026:
          * Mercado voluntario (VCS, Gold Standard): 30-80 R$/ton
          * Mercado regulado BR-MRR (projecao 2028+): 100-300 R$/ton
          * EU-ETS (referencia internacional): 250-400 R$/ton

    Returns
    -------
    float
        Receita anual em R$.
    """
    return max(co2_evitado_ton_ano, 0.0) * max(preco_credito_R_ton, 0.0)


def calcular_indicadores_completos(
    capex_extra_R: float,
    fluxos_nominais_anuais: List[float],
    taxa_desconto: float,
    horizonte_anos: int,
    payback_simples: Optional[float] = None,
    payback_descontado: Optional[float] = None,
    confiabilidade_pct: Optional[float] = None,
    confiabilidade_min_pct: float = 99.0,
) -> IndicadoresFinanceiros:
    """Empacota VPL, TIR, IBC e status num unico calculo.

    Parameters
    ----------
    capex_extra_R : float
        Investimento inicial (positivo). Sera convertido para -capex no ano 0
        para fins de calculo de TIR.
    fluxos_nominais_anuais : list of float
        Fluxos nominais (sem desconto) dos anos 1..N. Cada elemento e a
        economia liquida do ano (economia_vs_baseline - substituicoes).
    taxa_desconto : float
        Taxa de desconto real (fracao decimal).
    horizonte_anos : int
        Horizonte do projeto (anos).
    payback_simples, payback_descontado : float, optional
        Se ja calculados externamente, passar evita recomputacao.

    Returns
    -------
    IndicadoresFinanceiros
    """
    # VPL
    vpl = -capex_extra_R + sum(
        cf / (1.0 + taxa_desconto) ** (t + 1)
        for t, cf in enumerate(fluxos_nominais_anuais)
    )

    # TIR — adiciona CAPEX como fluxo do ano 0
    fluxos_para_tir = [-capex_extra_R] + list(fluxos_nominais_anuais)
    tir = calcular_tir(fluxos_para_tir)

    # IBC
    ibc = calcular_ibc(fluxos_nominais_anuais, taxa_desconto, capex_extra_R)

    # Paybacks (calcula se nao fornecidos)
    if payback_simples is None:
        payback_simples = _payback_simples(capex_extra_R, fluxos_nominais_anuais)
    if payback_descontado is None:
        payback_descontado = _payback_descontado(
            capex_extra_R, fluxos_nominais_anuais, taxa_desconto)

    status = classificar_status_financeiro(
        vpl, payback_descontado, payback_simples, horizonte_anos,
        confiabilidade_pct=confiabilidade_pct,
        confiabilidade_min_pct=confiabilidade_min_pct)

    return IndicadoresFinanceiros(
        VPL_R=vpl, TIR_aa=tir, IBC=ibc,
        payback_simples_anos=payback_simples,
        payback_descontado_anos=payback_descontado,
        horizonte_anos=horizonte_anos,
        CAPEX_R=capex_extra_R, status=status,
    )


def _payback_simples(capex: float, fluxos: List[float]) -> Optional[float]:
    """Payback nominal — primeiro ano em que sum(fluxos) >= capex."""
    if capex <= 0:
        return 0.0
    acum = 0.0
    for ano_idx, cf in enumerate(fluxos):
        prev = acum
        acum += cf
        if acum >= capex and cf > 0:
            frac = (capex - prev) / cf
            return (ano_idx) + frac  # ano_idx ja eh 0-based -> retorna anos
    return None


def _payback_descontado(capex: float, fluxos: List[float],
                        taxa: float) -> Optional[float]:
    """Payback descontado — primeiro ano em que VPL acumulado >= 0."""
    if capex <= 0:
        return 0.0
    vpl_acum = -capex
    for ano_idx, cf in enumerate(fluxos):
        ano = ano_idx + 1
        cf_desc = cf / (1.0 + taxa) ** ano
        prev = vpl_acum
        vpl_acum += cf_desc
        if vpl_acum >= 0 and cf_desc > 0:
            frac = -prev / cf_desc
            return (ano - 1) + frac
    return None


# ---------------------------------------------------------------------------
# Integracao SPECO + Engenharia Economica
# ---------------------------------------------------------------------------
def consolidar_com_speco(analise_speco, df_projecao) -> dict:
    """Sintetiza SPECO + indicadores financeiros num unico dict consolidado.

    Aproveita a coerencia entre as duas camadas:
      - SPECO (Tsatsaronis): custo EXERGETICO unitario c_ex (R$/kWh_ex)
        — visao termodinamica (eficiencia do uso da exergia).
      - Eng. Economica: VPL, TIR, IBC, status — visao de FLUXO DE CAIXA
        do projeto inteiro ao longo do horizonte.

    Os dois nao competem: SPECO eh microeconomia da exergia (R$/kWh em
    cada fonte), enquanto VPL/TIR sao do projeto como um todo. Mesmo
    `custo_anual_total_R` (SPECO) e `custo_op_R` (projecao ano-a-ano)
    sao computados independentemente — esta funcao apenas une as duas
    visoes em um relatorio executivo.

    Parameters
    ----------
    analise_speco : AnaliseExergoEconomicaHibrido
        Resultado de exergoeconomia.analisar_sistema().
    df_projecao : pd.DataFrame
        Saida de progressao_linear.projetar_configuracao() com attrs
        contendo TIR_aa, IBC, status_financeiro, payback_*, VPL_final.

    Returns
    -------
    dict
        Sumario consolidado com:
          # SPECO (visao exergetica)
          c_ex_global_R_kWh, LCOE_R_kWh, eta_ex_global, capex_total_R,
          custo_anual_total_R, co2_ton_ano
          # Financeiros (visao fluxo de caixa)
          horizonte_anos, VPL_R, TIR_aa, IBC, status_financeiro,
          payback_simples_anos, payback_descontado_anos,
          receita_carbono_total_R, CO2_evitado_ton
          # Confiabilidade (SPECO etapa 3)
          deficit_anual_kWh, indice_confiabilidade_pct
    """
    attrs = getattr(df_projecao, 'attrs', {})
    return {
        # ─── SPECO ─────────────────────────────────────────────────────
        "cenario": getattr(analise_speco, 'cenario', None),
        "configuracao": getattr(analise_speco, 'configuracao', None),
        "c_ex_global_R_kWh": getattr(analise_speco,
                                      'custo_exergia_global_R_por_kWh', None),
        "LCOE_R_kWh": getattr(analise_speco, 'LCOE_R_por_kWh', None),
        "eta_ex_global": getattr(analise_speco,
                                   'eficiencia_exergetica_global', None),
        "capex_total_R": getattr(analise_speco, 'capex_total_R', None),
        "custo_anual_speco_R": getattr(analise_speco,
                                         'custo_anual_total_R', None),
        "co2_emitido_ton_ano": getattr(analise_speco,
                                         'co2_emitido_ton_ano', None),
        # ─── Confiabilidade (SPECO etapa 3) ───────────────────────────
        "deficit_anual_kWh": getattr(analise_speco, 'deficit_anual_kWh', 0.0),
        "indice_confiabilidade_pct": getattr(
            analise_speco, 'indice_confiabilidade_pct', 100.0),
        # ─── Financeiros (Eng. Economica) ─────────────────────────────
        "horizonte_anos": attrs.get("horizonte_anos"),
        "VPL_R": attrs.get("VPL_final"),
        "TIR_aa": attrs.get("TIR_aa"),
        "IBC": attrs.get("IBC"),
        "status_financeiro": attrs.get("status_financeiro"),
        "payback_simples_anos": attrs.get("payback_simples"),
        "payback_descontado_anos": attrs.get("payback_descontado"),
        "receita_carbono_total_R": attrs.get("receita_carbono_total_R", 0.0),
        # CO2 evitado vem do DataFrame (ultima linha da coluna)
        "CO2_evitado_total_ton": (
            float(df_projecao["co2_evitado_ton"].iloc[-1])
            if "co2_evitado_ton" in df_projecao.columns else None
        ),
    }


def formatar_relatorio_executivo(sumario: dict) -> str:
    """Texto pronto para banca / capa do relatorio.

    Resume o sumario consolidado em texto formatado.
    """
    linhas = [
        "╔═══ RELATORIO EXECUTIVO ═══════════════════════════════════════",
        f"║ Cenario: {sumario.get('cenario')}   Configuracao: {sumario.get('configuracao')}",
        "║",
        "║ ── EXERGOECONOMIA (SPECO) ──",
        f"║ Custo exergetico global: {sumario.get('c_ex_global_R_kWh', 0):.3f} R$/kWh",
        f"║ LCOE:                    {sumario.get('LCOE_R_kWh', 0):.3f} R$/kWh",
        f"║ Eficiencia exergetica:   {sumario.get('eta_ex_global', 0)*100:.1f} %",
        f"║ CAPEX total:             R$ {sumario.get('capex_total_R', 0):,.0f}",
        f"║ CO2 emitido:             {sumario.get('co2_emitido_ton_ano', 0):.2f} ton/ano",
        f"║ Confiabilidade:          {sumario.get('indice_confiabilidade_pct', 0):.1f} %",
        "║",
        "║ ── INDICADORES FINANCEIROS ──",
        f"║ Horizonte:               {sumario.get('horizonte_anos')} anos",
        f"║ VPL:                     R$ {sumario.get('VPL_R', 0) or 0:,.0f}",
    ]
    tir = sumario.get('TIR_aa')
    if tir is not None:
        linhas.append(f"║ TIR:                     {tir*100:.1f} % a.a.")
    else:
        linhas.append("║ TIR:                     N/A")
    ibc = sumario.get('IBC')
    if ibc is not None:
        linhas.append(f"║ IBC:                     {ibc:.2f}  ({'viavel' if ibc > 1 else 'inviavel'})")
    pb = sumario.get('payback_descontado_anos')
    if pb is not None:
        linhas.append(f"║ Payback descontado:      {pb:.1f} anos")
    linhas.append(f"║ Status financeiro:       {sumario.get('status_financeiro')}")
    co2_ev = sumario.get('CO2_evitado_total_ton')
    if co2_ev:
        linhas.append(f"║ CO2 evitado (total):     {co2_ev:.1f} ton")
    rec_carb = sumario.get('receita_carbono_total_R', 0.0)
    if rec_carb > 0:
        linhas.append(f"║ Receita carbono total:   R$ {rec_carb:,.0f}")
    linhas.append("╚═══════════════════════════════════════════════════════════════")
    return "\n".join(linhas)
