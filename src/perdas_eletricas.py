"""
perdas_eletricas.py — Camada de perdas eletricas por pos-processamento.

Aplica fatores de perda em cada caminho de fluxo de energia, sem alterar
a otimizacao subjacente. Modela cabos AC, inversores externos, conexoes
e transformador (opcional).

Premissas de NAO-dupla-contagem (importante):
  * SOLAR_PR ja agrega perdas internas do sistema FV (cabeamento DC,
    inversor, temperatura, sombreamento). Fator aqui cobre apenas
    cabos AC externos (conservador, 0.99).
  * ETA_DIS da bateria ja esta no LP. battery_to_load mantido em 1.00
    para evitar dupla contagem.
  * Hidrocinetica Smart Free Stream: curva de potencia eh dada na
    saida do gerador AC. Fator aqui cobre cabos submarinos e
    conexoes (0.97-0.98).
  * Motor-gerador: fator 0.99 cobre apenas cabos do quadro AC.
  * Transformador: opcional (off-grid pode nao ter), 0.989 se ativado.

Aplicacao:
  Energia que efetivamente chega ao destino = Energia_origem * fator_caminho

Util para gerar tabelas "Origem da Energia Primaria" mostrando que para
entregar X kWh ao consumidor, foi necessario gerar X*(1/fator) kWh na
fonte (revela impacto operacional das perdas).
"""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


# Fatores tipicos calibrados conservadoramente — referencias:
#  - IEC 61853-1 (eficiencia BOS PV)
#  - Smart Hydro Power Smart Free Stream datasheet (cabeamento ate
#    barramento AC do gerador submerso)
#  - IEEE 1815 (eficiencia de transformadores distribuicao)
LOSS_FACTORS_DEFAULT = {
    # FV -> destino (SOLAR_PR cobre perdas internas; apenas cabos AC aqui)
    "solar_direct":     0.99,
    "solar_to_battery": 0.99,
    # Hidrocinetica -> destino (curva na saida do gerador AC)
    "hydro_direct":     0.97,
    "hydro_to_battery": 0.98,
    # Eolica -> destino (alternador + retificador + inversor)
    "wind_direct":      0.96,
    "wind_to_battery":  0.97,
    # Diesel -> destino (cabos AC apenas)
    "motor_direct":     0.99,
    "motor_to_battery": 0.99,
    # Bateria -> carga: ETA_DIS ja esta no LP, evita dupla contagem
    "battery_to_load":  1.00,
    # Transformador (opcional, off-grid frequentemente nao tem)
    "transformer":      0.989,
}


def effective_loss_factor(path: str,
                          factors: Optional[Dict[str, float]] = None,
                          use_transformer: bool = False) -> float:
    """Fator de perda efetivo para um caminho de fluxo.

    Multiplica o fator do caminho pelo fator do transformador
    se use_transformer=True.

    Parameters
    ----------
    path : str
        Nome do caminho: "solar_direct", "hydro_to_battery", etc.
    factors : dict, optional
        Dicionario customizado de fatores. Default usa LOSS_FACTORS_DEFAULT.
    use_transformer : bool, default False
        Se True, aplica fator_transformer multiplicativo.

    Returns
    -------
    float
        Fator efetivo (em [0, 1]).
    """
    f = factors or LOSS_FACTORS_DEFAULT
    base = f.get(path, 1.0)
    if use_transformer:
        base *= f.get("transformer", 1.0)
    return base


def aplicar_perdas_a_fluxos(fluxos: Dict[str, float],
                             factors: Optional[Dict[str, float]] = None,
                             use_transformer: bool = False) -> Dict[str, float]:
    """Aplica perdas aos fluxos agregados e retorna dict com campos
    derivados '_efetivo' e '_perda'.

    Parameters
    ----------
    fluxos : dict
        Dicionario com chaves como 'fv_load_kWh', 'fv_bat_kWh',
        'dsl_load_kWh', 'dsl_bat_kWh', 'bat_load_kWh' (cada um eh a
        energia que SAIU da fonte, antes das perdas).
    factors : dict, optional
        Custom factors.
    use_transformer : bool, default False

    Returns
    -------
    dict
        Mesmas chaves + variantes:
          *_efetivo: energia que chegou ao destino
          *_perda:   energia perdida no caminho
        Plus agregados:
          total_perdas_kWh: soma de todas perdas
          fracao_perdas:   total / energia_origem
    """
    mapeamento = {
        "fv_load_kWh":  "solar_direct",
        "fv_bat_kWh":   "solar_to_battery",
        "hyd_load_kWh": "hydro_direct",
        "hyd_bat_kWh":  "hydro_to_battery",
        "eol_load_kWh": "wind_direct",
        "eol_bat_kWh":  "wind_to_battery",
        "dsl_load_kWh": "motor_direct",
        "dsl_bat_kWh":  "motor_to_battery",
        "bat_load_kWh": "battery_to_load",
    }
    out = dict(fluxos)
    total_origem = 0.0
    total_perdas = 0.0

    for chave_fluxo, caminho in mapeamento.items():
        energia_origem = float(fluxos.get(chave_fluxo, 0.0))
        if energia_origem <= 0:
            continue
        fator = effective_loss_factor(caminho, factors, use_transformer)
        energia_efetiva = energia_origem * fator
        perda = energia_origem - energia_efetiva
        out[f"{chave_fluxo}_efetivo"] = energia_efetiva
        out[f"{chave_fluxo}_perda"] = perda
        total_origem += energia_origem
        total_perdas += perda

    out["total_origem_kWh"] = total_origem
    out["total_perdas_kWh"] = total_perdas
    out["fracao_perdas"] = (total_perdas / total_origem) if total_origem > 0 else 0.0
    out["transformer_aplicado"] = use_transformer
    return out


def tabela_origem_perdas(perfil_decomposto: pd.DataFrame,
                          factors: Optional[Dict[str, float]] = None,
                          use_transformer: bool = False) -> pd.DataFrame:
    """Gera tabela "Origem das Perdas" a partir do perfil decomposto.

    Parameters
    ----------
    perfil_decomposto : pd.DataFrame
        Saida de fluxos_decompostos.decompor_fluxos_horarios.
    factors : dict, optional
    use_transformer : bool, default False

    Returns
    -------
    pd.DataFrame
        Colunas: Caminho, Origem, Destino, Energia_origem_kWh,
                 Fator_perda, Energia_efetiva_kWh, Perda_kWh.
    """
    df = perfil_decomposto
    fluxos_agregados = {
        "fv_load_kWh":  df["E_fv_load_kWh"].sum() if "E_fv_load_kWh" in df else 0.0,
        "fv_bat_kWh":   df["E_fv_bat_kWh"].sum() if "E_fv_bat_kWh" in df else 0.0,
        "dsl_load_kWh": df["E_dsl_load_kWh"].sum() if "E_dsl_load_kWh" in df else 0.0,
        "dsl_bat_kWh":  df["E_dsl_bat_kWh"].sum() if "E_dsl_bat_kWh" in df else 0.0,
        "bat_load_kWh": df["E_bat_load_kWh"].sum() if "E_bat_load_kWh" in df else 0.0,
    }

    rows = [
        ("solar_direct",      "FV",      "Carga",   fluxos_agregados["fv_load_kWh"]),
        ("solar_to_battery",  "FV",      "Bateria", fluxos_agregados["fv_bat_kWh"]),
        ("motor_direct",      "Diesel",  "Carga",   fluxos_agregados["dsl_load_kWh"]),
        ("motor_to_battery",  "Diesel",  "Bateria", fluxos_agregados["dsl_bat_kWh"]),
        ("battery_to_load",   "Bateria", "Carga",   fluxos_agregados["bat_load_kWh"]),
    ]

    linhas = []
    for caminho, origem, destino, E_orig in rows:
        if E_orig <= 0:
            continue
        fator = effective_loss_factor(caminho, factors, use_transformer)
        E_efet = E_orig * fator
        linhas.append({
            "Caminho": caminho,
            "Origem": origem,
            "Destino": destino,
            "Energia_origem_kWh": round(E_orig, 1),
            "Fator_perda": round(fator, 4),
            "Energia_efetiva_kWh": round(E_efet, 1),
            "Perda_kWh": round(E_orig - E_efet, 2),
        })
    return pd.DataFrame(linhas)


def tabela_premissas_perdas(factors: Optional[Dict[str, float]] = None,
                             use_transformer: bool = False) -> pd.DataFrame:
    """Documenta as premissas da camada de perdas para apresentacao.

    Returns
    -------
    pd.DataFrame
        Colunas: Parametro, Valor, Descricao.
    """
    f = factors or LOSS_FACTORS_DEFAULT
    descricoes = {
        "solar_direct": "Cabos AC externos do FV ate barramento (SOLAR_PR cobre interno)",
        "solar_to_battery": "Cabos AC externos FV->bateria",
        "hydro_direct": "Cabos submarinos hidrocinetica->barramento AC",
        "hydro_to_battery": "Cabos AC hidrocinetica->bateria",
        "wind_direct": "Alternador + retificador + inversor + cabos eolica",
        "wind_to_battery": "Cadeia AC eolica->bateria",
        "motor_direct": "Cabos AC motor-gerador->barramento",
        "motor_to_battery": "Cabos AC motor->bateria",
        "battery_to_load": "(=1.00) ETA_DIS ja embutido no LP; evita dupla contagem",
        "transformer": "Eficiencia tipica transformador distribuicao",
    }
    linhas = []
    for k, v in f.items():
        linhas.append({
            "Parametro": k,
            "Valor": v,
            "Descricao": descricoes.get(k, ""),
        })
    linhas.append({
        "Parametro": "USE_TRANSFORMER_LOSSES",
        "Valor": use_transformer,
        "Descricao": "Se True, multiplica todos fatores por fator_transformer",
    })
    return pd.DataFrame(linhas)
