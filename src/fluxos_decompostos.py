"""
fluxos_decompostos.py — Decomposicao dos fluxos de energia (D1-D7).

A otimizacao retorna agregados por fonte (E_fv_uso, E_dsl, Q_carga, Q_desc)
mas para visualizacao Sankey e analise de origem da energia eh util saber
EXATAMENTE quanto cada fonte entregou a cada destino.

Estrutura (analoga ao MILP do projeto Microgrid Amazonia):
  D1: E_fv_uso  = E_fv_load   + E_fv_bat
  D2: E_dsl     = E_dsl_load  + E_dsl_bat
  D3: Q_carga   = E_fv_bat    + E_dsl_bat
  D4: Q_desc    = E_bat_load
  D5: carga     = E_fv_load + E_dsl_load + E_bat_load + ENS

A decomposicao eh feita por POS-PROCESSAMENTO determinístico do perfil
horario, com prioridade fisica:
  1. FV vai prioritariamente direto a carga (livre, limpo, sem perdas)
  2. Bateria descarrega o que falta apos FV
  3. Diesel preenche os deficits restantes
  4. Carga da bateria (Q_carga) vem prioritariamente de FV excedente,
     diesel completa apenas o necessario

Nao altera a otimizacao — apenas decompoe os agregados em fluxos por
caminho. Util para tabela "Origem da Energia" e diagrama Sankey.
"""
from __future__ import annotations

import pandas as pd


def decompor_fluxos_horarios(perfil_df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona colunas decompostas ao perfil horario.

    Parameters
    ----------
    perfil_df : pd.DataFrame
        Saida de otimizar_horario(salvar_perfil=True), com colunas:
        hora, carga_kW, E_fv_uso_kWh, E_dsl_kWh, Q_carga_kWh, Q_desc_kWh,
        ENS_kWh, Y_fv_disp_kW.

    Returns
    -------
    pd.DataFrame
        Copia do perfil com colunas extras:
        E_fv_load_kWh, E_fv_bat_kWh, E_dsl_load_kWh, E_dsl_bat_kWh,
        E_bat_load_kWh, curtailment_fv_kWh.
    """
    df = perfil_df.copy()

    carga = df["carga_kW"].to_numpy()  # kW = kWh em dt=1h
    e_fv = df["E_fv_uso_kWh"].to_numpy()
    e_dsl = df["E_dsl_kWh"].to_numpy()
    q_carga = df["Q_carga_kWh"].to_numpy()
    q_desc = df["Q_desc_kWh"].to_numpy()
    ens = df["ENS_kWh"].to_numpy() if "ENS_kWh" in df.columns else 0.0 * carga

    # D1: FV → load (prioridade) e FV → bat (resto)
    # FV destinado a carga = min(FV total, carga atendida pela renovavel)
    # Mas o LP ja decidiu Q_carga, entao:
    #   - FV → bat eh limitado por Q_carga (bat so aceita o que cabe) e por E_fv (FV total)
    #   - FV → load = E_fv - FV → bat
    # Heuristica: FV vai prioritariamente para carga.
    # demanda eh carga liquida nao coberta por bat → load
    # mas bat → load vem da decisao do LP (Q_desc)

    # Carga liquida apos bateria
    # carga = E_fv_load + E_dsl_load + E_bat_load + ENS
    # E_bat_load = Q_desc  (toda descarga vai para a carga)
    e_bat_load = q_desc.copy()

    # demanda residual apos bateria = carga - ENS - bat_load
    carga_apos_bat = carga - ens - e_bat_load
    carga_apos_bat = carga_apos_bat.clip(min=0.0)

    # FV → load eh min(E_fv, carga_apos_bat); FV → bat = E_fv - FV → load
    e_fv_load = pd.Series(e_fv).combine(
        pd.Series(carga_apos_bat), lambda a, b: min(a, b)
    ).to_numpy()
    e_fv_bat = e_fv - e_fv_load
    e_fv_bat = e_fv_bat.clip(min=0.0)

    # FV → bat nao pode ser mais que Q_carga (excesso vira curtailment)
    excesso_fv_para_bat = (e_fv_bat - q_carga).clip(min=0.0)
    e_fv_bat = e_fv_bat - excesso_fv_para_bat  # corrige
    curtailment_fv = excesso_fv_para_bat

    # DSL → bat = Q_carga - FV → bat (o que falta para encher a bat veio do diesel)
    e_dsl_bat = (q_carga - e_fv_bat).clip(min=0.0)

    # DSL → load = E_dsl - DSL → bat
    e_dsl_load = (e_dsl - e_dsl_bat).clip(min=0.0)

    df["E_fv_load_kWh"] = e_fv_load
    df["E_fv_bat_kWh"] = e_fv_bat
    df["E_dsl_load_kWh"] = e_dsl_load
    df["E_dsl_bat_kWh"] = e_dsl_bat
    df["E_bat_load_kWh"] = e_bat_load
    df["curtailment_fv_kWh"] = curtailment_fv

    return df


def sumario_origem_energia(perfil_decomposto: pd.DataFrame) -> pd.DataFrame:
    """Tabela agregada de origem da energia (anual).

    Retorna DataFrame com origem, destino e energia anual em kWh.
    Pronto para alimentar diagrama Sankey ou tabela de banca.
    """
    df = perfil_decomposto
    fluxos = [
        ("FV",      "Carga",   df["E_fv_load_kWh"].sum()),
        ("FV",      "Bateria", df["E_fv_bat_kWh"].sum()),
        ("Diesel",  "Carga",   df["E_dsl_load_kWh"].sum()),
        ("Diesel",  "Bateria", df["E_dsl_bat_kWh"].sum()),
        ("Bateria", "Carga",   df["E_bat_load_kWh"].sum()),
    ]
    if "ENS_kWh" in df.columns:
        fluxos.append(("ENS", "Carga", df["ENS_kWh"].sum()))
    if "curtailment_fv_kWh" in df.columns:
        fluxos.append(("FV", "Curtailment", df["curtailment_fv_kWh"].sum()))

    out = pd.DataFrame(fluxos, columns=["Origem", "Destino", "Energia_kWh_ano"])
    total_servido = (out.loc[out["Destino"] == "Carga", "Energia_kWh_ano"].sum()
                     - out.loc[out["Origem"] == "ENS", "Energia_kWh_ano"].sum())
    if total_servido > 0:
        out["Frac_carga"] = out["Energia_kWh_ano"] / total_servido
    return out
