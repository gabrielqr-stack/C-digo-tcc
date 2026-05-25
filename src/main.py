"""
main.py - Orquestrador da analise completa do sistema hibrido.

Pipeline principal (default - sempre executa):
  0. Simulacao 0D do motor MWM D229.6 (opcional via --skip-motor)
  1. Gera TMY sintetico de Manaus + 3 cenarios de carga (A/B/C)
  2. Despacho horario + exergoeconomia (3 cenarios x N configs canonicas)
  3. Projecao 15 anos (VPL, payback, LCOE, CO2)
  4. Otimizacao LP + sensibilidade 10/15/25 a (C15)
  5. Tabelas CSV, figuras e relatorio PDF

Pos-analises opcionais (flags --with-*):
  --with-grid          Grid fatorial grosso (~150 configs, ~5 min)
  --with-grid-refinado Grid refinado na vizinhanca do otimo LP (80 configs, ~2 min)
  --with-cross-validate Triangulacao nominal/LP/grid (instantaneo, requer --with-grid)
  --with-mc            Monte Carlo economico (N=1000, ~30 s)
  --with-mc-ext        MC meteo+demanda+economia (N=500, ~3 min, requer --with-mc)
  --with-mc-reotim     MC com re-otimizacao LP (N=1000, ~2 min)
  --with-sobol         Sobol variance-based (3584 evals/cen, ~1 s)
  --all-analyses       Executa tudo acima na ordem correta de dependencias

Estetica: plot_style.aplicar_estilo() uniformiza figuras em todos os modulos.

Uso tipico:
  python src/main.py                          # pipeline principal
  python src/main.py --skip-motor             # pula 0D (mais rapido)
  python src/main.py --all-analyses           # tudo, inclusive pos-analises
  python src/main.py --with-mc --with-sobol   # apenas MC e Sobol
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict

# Tornar imports locais robustos quando executado de qualquer lugar
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cenarios import construir_cenarios
from despacho import (CONFIGURACOES, construir_sistema_padrao,
                      simular_despacho, ResultadoDespacho)
from exergoeconomia import (AnaliseExergoEconomicaHibrido,
                            ParametrosExergoEconomicos, analisar_sistema)
# ModeloBateria importada via construir_sistema_padrao no despacho
from meteorologia import gerar_tmy_manaus
from otimizacao import rodar_pipeline_otimizacao
from plot_style import aplicar_estilo
from progressao_linear import (ParametrosProjecao, calcular_baseline_diesel,
                               projetar_configuracao)
from relatorios import gerar_todos_relatorios


BASE_DIR = str(SCRIPT_DIR.parent)  # raiz do projeto (pasta PROJETO TCC)
BSFC_DEFAULT = 218.4
CO2_DEFAULT_G_KWH = 742.3
NOX_DEFAULT_G_KWH = 10.0
FULIGEM_DEFAULT_G_KWH = 1.0


def _timer(label: str, t0: float) -> None:
    print(f"  [{time.time()-t0:5.1f}s] {label}")


def rodar_motor_0d() -> dict:
    """Executa simulacao 0D do MWM D229.6, valida criterios, gera figuras e
    computa indicadores exergeticos do motor (alimentados em exergoeconomia.py).

    Tambem gera AUTOMATICAMENTE as tabelas auxiliares:
      - motor_curva_carga.csv (BSFC vs carga, 6 pontos)
      - motor_balanco_exergetico.csv (decomposicao da Ex_fuel)

    O sensibilidade (motor_sensibilidade.csv) e gerado on-demand via
    `python src/motor_extensoes.py`, pois e mais lento (~1 min).
    """
    from motor_0d import simular_motor_nominal
    from motor_validacao import imprimir_validacao, validar_motor_completo
    res = simular_motor_nominal()
    val = validar_motor_completo(res, BASE_DIR)
    imprimir_validacao(val)

    # Extensoes do motor: gera tabelas auxiliares de uso obrigatorio nas
    # figuras e tabelas do PDF/Excel. Antes nao eram regeneradas
    # automaticamente, exigindo `python src/motor_extensoes.py` manual.
    try:
        from motor_extensoes import rodar_curva_carga, decompor_exergia
        rodar_curva_carga(BASE_DIR, verbose=False)
        decompor_exergia(res, BASE_DIR, verbose=False)
    except Exception as exc:
        print(f"  [aviso] extensoes do motor 0D falharam: {exc}")

    return {
        "potencia_kW": res.potencia_kW,
        "BSFC_g_kWh": res.bsfc_g_kWh,
        "ISFC_g_kWh": val.ISFC_g_kWh,
        "eta_i_percent": res.eta_i_percent,
        "eficiencia_termica_%": res.eficiencia_termica,
        "p_max_bar": res.p_max_bar,
        "T_max_K": res.T_max_K,
        "NOx_ppm": res.NOx_ppm,
        "CO2_g_kWh": res.CO2_g_kWh,
        "Ex_destruida_kW": val.ex.Ex_destruida_kW,
        "eta_ex_ciclo_percent": val.ex.eta_exergetica_percent,
        "Ex_quimica_kJ_por_ciclo": val.Ex_quimica_kJ_por_ciclo,
        "custo_exergia_motor_R_kWh_ex": val.custo_exergia_motor_R_kWh_ex,
        "todos_criterios_ok": val.todos_ok,
    }


def rodar_pipeline(
    bsfc_g_kWh: float = BSFC_DEFAULT,
    co2_g_kWh: float = CO2_DEFAULT_G_KWH,
    nox_g_kWh: float = NOX_DEFAULT_G_KWH,
    fuligem_g_kWh: float = FULIGEM_DEFAULT_G_KWH,
    dia_plot: int = 180,
    modo_rio_negro: bool = True,
    mapa_bsfc=None,
) -> Dict[str, str]:
    t0 = time.time()
    print("1/6 Gerando cenarios e meteorologia...")
    cenarios = construir_cenarios()
    meteo = gerar_tmy_manaus()
    _timer("ok", t0)

    # Anuncia se o mapa 0D dinamico esta ativo
    if mapa_bsfc is not None:
        n_pts = len(mapa_bsfc)
        bsfc_max = float(mapa_bsfc["BSFC_g_kWh"].max())
        bsfc_min = float(mapa_bsfc["BSFC_g_kWh"].min())
        print(f"  [0D dinamico] mapa BSFC com {n_pts} pontos: "
              f"{bsfc_min:.1f}-{bsfc_max:.1f} g/kWh (substitui curva U fenom.)")

    if modo_rio_negro:
        p_eco = ParametrosExergoEconomicos.modo_rio_negro()
        bonus_PR_fv = 1.07  # resfriamento natural sobre agua
        print(f"  [modo Rio Negro] CAPEX +15% logistico | "
              f"FV +0.40 R$/Wp estrutura flutuante | "
              f"diesel R${p_eco.preco_diesel_R_L:.2f}/L | "
              f"bonus_PR_FV={bonus_PR_fv:.2f}")
    else:
        p_eco = ParametrosExergoEconomicos()
        bonus_PR_fv = 1.0
        print("  [modo Manaus urbano] parametros padrao")
    p_proj = ParametrosProjecao()

    resultados: Dict[str, Dict[str, ResultadoDespacho]] = {}
    analises: Dict[str, Dict[str, AnaliseExergoEconomicaHibrido]] = {}
    projecoes: Dict[str, Dict] = {}

    n_cfgs = len(CONFIGURACOES)
    print(f"2/6 Despacho horario + exergoeconomia (3 cenarios x {n_cfgs} configs)...")
    for cod, cen in cenarios.items():
        sys_dict = construir_sistema_padrao(cen, bsfc_g_kWh=bsfc_g_kWh,
                                            bonus_PR_fv=bonus_PR_fv,
                                            mapa_bsfc=mapa_bsfc)
        resultados[cod] = {}
        analises[cod] = {}
        for cfg in CONFIGURACOES:
            # clone preserva parametros (temperatura Manaus, DoD, ciclos)
            bat = sys_dict["bateria"].clone_com_capacidade(
                sys_dict["bateria"].capacidade_kWh)
            r = simular_despacho(cfg, cen, meteo, sys_dict["fv"], sys_dict["eolica"],
                                 bat, sys_dict["diesel"],
                                 hidro=sys_dict["hidro"])
            a = analisar_sistema(r, cen, sys_dict["fv"], sys_dict["eolica"], bat,
                                 sys_dict["diesel"], p_eco,
                                 co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
                                 hidro=sys_dict["hidro"])
            resultados[cod][cfg] = r
            analises[cod][cfg] = a
        _timer(f"cenario {cod}: {n_cfgs} configs ok", t0)

    print(f"3/6 Projecao {p_proj.vida_anos} anos (3 cenarios x {n_cfgs} configs, baseline=diesel puro)...")
    baselines: Dict[str, dict] = {}
    for cod, cen in cenarios.items():
        sys_dict = construir_sistema_padrao(cen, bsfc_g_kWh=bsfc_g_kWh,
                                            bonus_PR_fv=bonus_PR_fv,
                                            mapa_bsfc=mapa_bsfc)
        # Baseline diesel pre-computada evita recomputo em cada config
        baseline = calcular_baseline_diesel(cen, meteo, sys_dict["diesel"],
                                            p_eco, p_proj,
                                            co2_g_kWh, nox_g_kWh, fuligem_g_kWh)
        baselines[cod] = baseline
        projecoes[cod] = {}
        for cfg in CONFIGURACOES:
            df = projetar_configuracao(cfg, cen, meteo, sys_dict["fv"],
                                       sys_dict["eolica"],
                                       sys_dict["bateria"].capacidade_kWh,
                                       sys_dict["diesel"], p_eco, p_proj,
                                       co2_g_kWh, nox_g_kWh, fuligem_g_kWh,
                                       baseline_diesel=baseline,
                                       hidro=sys_dict["hidro"])
            projecoes[cod][cfg] = df
        _timer(f"cenario {cod}: projecao ok", t0)

    print("4/6 Otimizacao LP + sensibilidade 10/15/25 a (C15 CONFIG OTIMA)...")
    resultado_otim = rodar_pipeline_otimizacao(
        cenarios, meteo, p_eco, p_proj, baselines_diesel=baselines,
        bsfc_g_kWh=bsfc_g_kWh, co2_g_kWh=co2_g_kWh,
        nox_g_kWh=nox_g_kWh, fuligem_g_kWh=fuligem_g_kWh,
        horizontes_sens=[10, 15, 25],
        bonus_PR_fv=bonus_PR_fv,
        mapa_bsfc=mapa_bsfc)
    _timer("otimizacao + sensibilidade ok", t0)

    print("5/6 Gerando tabelas e figuras...")
    saidas = gerar_todos_relatorios(resultados, analises, projecoes, cenarios,
                                    BASE_DIR, dia_despacho_plot=dia_plot,
                                    resultado_otim=resultado_otim)
    _timer("tabelas + figuras ok", t0)

    # Extensoes da exergoeconomia (8 analises: Sankey, c_p,k, Tsatsaronis,
    # projecao c_ex, Pareto CO2, perfis 24h, CO2 social, risco-retorno)
    print("5b/6 Extensoes exergoeconomicas (8 analises)...")
    try:
        from exergoeconomia_extensoes import rodar_extensoes_exergoeconomia
        rodar_extensoes_exergoeconomia(
            analises, resultados, BASE_DIR,
            config="OTIMO",
            projecoes=projecoes, cenarios_obj=cenarios,
            verbose=True)
        _timer("extensoes exergoeconomicas ok", t0)
    except Exception as exc:
        print(f"  [aviso] falha nas extensoes da exergoeconomia: {exc}")

    # Extensoes do LP (duais + sens param + breakeven + diagrama + restr ativas)
    print("5c/6 Extensoes do LP (duais + sens-param + breakeven + diagrama)...")
    try:
        from otimizacao_extensoes import rodar_extensoes_otimizacao
        rodar_extensoes_otimizacao(
            cenarios, meteo, p_eco,
            horizonte_anos=15,
            bsfc_g_kWh=bsfc_g_kWh,
            co2_g_kWh=co2_g_kWh, nox_g_kWh=nox_g_kWh,
            fuligem_g_kWh=fuligem_g_kWh,
            bonus_PR_fv=bonus_PR_fv,
            base_dir=BASE_DIR, verbose=True)
        _timer("extensoes LP ok", t0)
    except Exception as exc:
        print(f"  [aviso] falha nas extensoes do LP: {exc}")

    print("6/6 Gerando PDF unico (metodologia_completa.pdf) com todas as legendas...")
    try:
        from gerar_pdf_metodologia import main as gerar_pdf_main
        gerar_pdf_main()
        pdf_final = os.path.join(BASE_DIR, "outputs", "metodologia_completa.pdf")
        saidas["pdf"] = pdf_final
        _timer("PDF unico ok", t0)
    except Exception as exc:
        print(f"  [aviso] falha ao gerar metodologia_completa.pdf: {exc}")
        saidas["pdf"] = None

    # XLSX consolidado (todas as tabelas em 1 arquivo Excel-friendly)
    print("6b/6 Exportando todas as tabelas em XLSX consolidado...")
    try:
        from exportar_tabelas_excel import exportar_todas_tabelas
        xlsx_path = exportar_todas_tabelas(verbose=True)
        saidas["xlsx_tabelas"] = xlsx_path
        _timer("XLSX consolidado ok", t0)
    except Exception as exc:
        print(f"  [aviso] falha ao gerar XLSX: {exc}")

    print("\n--- Resumo final ---")
    _imprimir_resumo(resultados, analises, projecoes)
    _imprimir_resumo_otimizacao(resultado_otim)
    if saidas.get("pdf"):
        print(f"\nPDF consolidado:           {saidas['pdf']}")
    print(f"Resumo CSV:                {saidas['resumo_csv']}")
    print(f"Tabela exergoeconomica:    {saidas['tabela_exergo_csv']}")
    if "tabela_otim_csv" in saidas:
        print(f"Tabela otimizacao (C15):   {saidas['tabela_otim_csv']}")
        print(f"Sensibilidade horizonte:   {saidas['tabela_sens_csv']}")
    _timer("pipeline completo", t0)
    return saidas


def _imprimir_resumo_otimizacao(resultado_otim) -> None:
    print("\n  --- Dimensionamento otimo (C15) por cenario ---")
    cab = (f"  {'cen':3s} {'FV_kWp':>7s} {'BAT_kWh':>8s} {'EOL_kW':>7s} "
           f"{'h_DSL':>6s} {'equiv':>5s} {'CAPEX_k':>9s} {'c_ex_LP':>8s} "
           f"{'c_ex_real':>10s} {'fr_renov%':>10s} {'VPL_k':>8s}")
    print(cab); print("  " + "-" * (len(cab) - 2))
    for cod, o in resultado_otim.otimos_por_cenario.items():
        a = resultado_otim.analise_c15[cod]
        r = resultado_otim.despacho_c15[cod]
        df = resultado_otim.projecao_c15[cod]
        equiv = o.config_equivalente or "n/a"
        print(f"  {cod:3s} {o.kWp_FV:7.2f} {o.kWh_BAT:8.2f} {o.kW_EOL:7.2f} "
              f"{o.horas_diesel_ano:6.0f} {equiv:>5s} {o.CAPEX_otimo_R/1000:9.0f} "
              f"{o.c_ex_implicito_R_kWh:8.2f} "
              f"{a.custo_exergia_global_R_por_kWh:10.2f} "
              f"{r.fracao_renovavel*100:10.1f} "
              f"{df.attrs.get('VPL_final',0)/1000:8.1f}")
    print("\n  --- Sensibilidade 10/15/25a ---")
    print(resultado_otim.tabela_sensibilidade[[
        "cenario", "horizonte_anos", "kWp_FV_otimo", "kWh_BAT_otimo",
        "c_ex_implicito_R_kWh"
    ]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def _imprimir_resumo(resultados, analises, projecoes) -> None:
    # Pega horizonte do primeiro DF
    h_anos = 15
    for cod in projecoes:
        for cfg in projecoes[cod]:
            h_anos = projecoes[cod][cfg].attrs.get("horizonte_anos", 15)
            break
        break
    cab = (f"  {'cen':3s} {'configuracao':30s} {'CAPEX_k':>9s} {'c_ex':>5s} "
           f"{'LCOE':>6s} {f'VPL{h_anos}a_k':>9s} {'renov%':>7s} {'pbk':>5s} "
           f"{'CO2ev':>7s}")
    print(cab); print("  " + "-" * (len(cab) - 2))
    for cod in resultados:
        for cfg in resultados[cod]:
            r = resultados[cod][cfg]
            a = analises[cod][cfg]
            df = projecoes[cod][cfg]
            vpl = df.attrs.get("VPL_final", 0.0) / 1000
            pbk = df.attrs.get("payback_simples")
            pbk_s = f"{pbk:5.1f}" if pbk is not None else "  n/a"
            co2ev = df["co2_evitado_ton"].iloc[-1]
            print(f"  {cod:3s} {cfg:30s} "
                  f"{a.capex_total_R/1000:9.0f} "
                  f"{a.custo_exergia_global_R_por_kWh:5.2f} "
                  f"{a.LCOE_R_por_kWh:6.2f} "
                  f"{vpl:9.1f} "
                  f"{r.fracao_renovavel*100:7.1f} "
                  f"{pbk_s:5s} "
                  f"{co2ev:7.1f}")


def rodar_pos_analises(args, co2_g_kWh: float = CO2_DEFAULT_G_KWH) -> None:
    """Executa os modulos de pos-analise selecionados por flags.

    Ordem de dependencias:
      grid_fatorial -> cross_validate (precisa do CSV do grid)
      grid_fatorial -> grid_refinado (importa simular_config_grid)
      monte_carlo    -> monte_carlo_estendido (compara CSVs)
      monte_carlo    -> sobol_analysis (reusa DISTRIBUICOES, dimensionamentos)
      monte_carlo_reotim e independente do resto.
    """
    etapas = []
    if args.with_grid or args.all_analyses:
        etapas.append(("grid_fatorial", "Grid fatorial grosso"))
    if args.with_grid_refinado or args.all_analyses:
        etapas.append(("grid_refinado", "Grid refinado na vizinhanca do otimo"))
    if args.with_cross_validate or args.all_analyses:
        etapas.append(("cross_validate", "Triangulacao nominal/LP/grid"))
    if args.with_mc or args.all_analyses:
        etapas.append(("monte_carlo", "Monte Carlo economico"))
    if args.with_mc_ext or args.all_analyses:
        etapas.append(("monte_carlo_estendido", "MC meteo+demanda+economia"))
    if args.with_mc_reotim or args.all_analyses:
        etapas.append(("monte_carlo_reotim", "MC com re-otimizacao LP"))
    if args.with_sobol or args.all_analyses:
        etapas.append(("sobol_analysis", "Sobol variance-based"))

    if not etapas:
        return

    print("\n" + "=" * 70)
    print(f"POS-ANALISES ({len(etapas)} etapa(s))")
    print("=" * 70)

    for modulo, descricao in etapas:
        print(f"\n--- {descricao} ({modulo}.py) ---")
        t0 = time.time()
        try:
            if modulo == "grid_fatorial":
                import grid_fatorial
                grid_fatorial.main(horizonte_anos=15)
            elif modulo == "grid_refinado":
                import grid_refinado
                grid_refinado.main()
            elif modulo == "cross_validate":
                import cross_validate
                cross_validate.main()
            elif modulo == "monte_carlo":
                import monte_carlo
                monte_carlo.main(n=args.mc_n, seed=args.seed)
            elif modulo == "monte_carlo_estendido":
                import monte_carlo_estendido
                monte_carlo_estendido.main(n=args.mc_ext_n, seed=args.seed)
            elif modulo == "monte_carlo_reotim":
                import monte_carlo_reotim
                monte_carlo_reotim.main(n=args.mc_reotim_n, seed=args.seed)
            elif modulo == "sobol_analysis":
                import sobol_analysis
                sobol_analysis.main(N=args.sobol_n, seed=args.seed)
            _timer(f"{modulo} ok", t0)
        except Exception as e:
            print(f"  [ERRO] {modulo} falhou: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Orquestrador do TCC - sistema hibrido Manaus",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # --- pipeline principal ---
    ap.add_argument("--skip-motor", action="store_true",
                    help=f"Pula simulacao 0D e usa BSFC={BSFC_DEFAULT} g/kWh")
    ap.add_argument("--dia-plot", type=int, default=180,
                    help="Dia-base do plot de despacho (1..359)")
    ap.add_argument("--skip-core", action="store_true",
                    help="Pula o pipeline principal (util se apenas pos-analises)")
    ap.add_argument("--no-rio-negro", action="store_true",
                    help="Desliga o modo Rio Negro (volta a parametros Manaus urbano).")
    ap.add_argument("--skip-motor-map", action="store_true",
                    help="Pula a geracao do mapa BSFC 0D (usa curva U fenomenologica)")
    ap.add_argument("--regerar-motor-map", action="store_true",
                    help="Forca regeracao do mapa BSFC 0D (ignora cache pickle)")

    # --- pos-analises ---
    g = ap.add_argument_group("pos-analises (opcionais)")
    g.add_argument("--with-grid", action="store_true",
                   help="Grid fatorial grosso (7x6x4x2 = 336 configs brutas)")
    g.add_argument("--with-grid-refinado", action="store_true",
                   help="Grid refinado na vizinhanca do otimo LP")
    g.add_argument("--with-cross-validate", action="store_true",
                   help="Triangulacao nominal/LP/grid (precisa de --with-grid)")
    g.add_argument("--with-mc", action="store_true",
                   help="Monte Carlo economico (5 parametros, dispatch fixo)")
    g.add_argument("--with-mc-ext", action="store_true",
                   help="MC estendido (+meteo+demanda, re-despacho)")
    g.add_argument("--with-mc-reotim", action="store_true",
                   help="MC com re-otimizacao LP por iteracao")
    g.add_argument("--with-sobol", action="store_true",
                   help="Sobol variance-based sensitivity analysis")
    g.add_argument("--with-integrado", action="store_true",
                   help="MILP integrado novo (capacidades + despacho + cenarios)")
    g.add_argument("--all-analyses", action="store_true",
                   help="Executa todas as pos-analises na ordem correta")

    # --- parametros das pos-analises ---
    p = ap.add_argument_group("parametros das pos-analises")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mc-n", type=int, default=1000,
                   help="N iteracoes do MC economico (default 1000)")
    p.add_argument("--mc-ext-n", type=int, default=500,
                   help="N iteracoes do MC estendido (default 500)")
    p.add_argument("--mc-reotim-n", type=int, default=1000,
                   help="N iteracoes do MC reotim (default 1000)")
    p.add_argument("--sobol-n", type=int, default=512,
                   help="N base de Saltelli para Sobol (default 512)")

    args = ap.parse_args()

    # Estilo grafico uniforme para o pipeline principal
    aplicar_estilo()

    bsfc = BSFC_DEFAULT
    co2 = CO2_DEFAULT_G_KWH
    nox = NOX_DEFAULT_G_KWH
    fuligem = FULIGEM_DEFAULT_G_KWH

    if not args.skip_core:
        if not args.skip_motor:
            print("0/5 Simulando motor MWM D229.6 (0D)...")
            t0 = time.time()
            try:
                m = rodar_motor_0d()
                bsfc = m["BSFC_g_kWh"]
                co2 = m["CO2_g_kWh"]
                print(f"  P={m['potencia_kW']:.1f}kW  BSFC={bsfc:.1f}g/kWh  "
                      f"eta={m['eficiencia_termica_%']:.1f}%  "
                      f"Pmax={m['p_max_bar']:.1f}bar  NOx={m['NOx_ppm']:.0f}ppm")
                _timer("motor ok", t0)
            except Exception as e:
                print(f"  motor_0d falhou ({type(e).__name__}: {e}); "
                      f"usando BSFC={BSFC_DEFAULT}")
        else:
            print(f"0/5 Motor 0D pulado - usando BSFC={bsfc:.1f} g/kWh")

        # --- Mapa BSFC dinamico (acopla 0D ao despacho/LP) ----------------
        mapa_bsfc = None
        if not args.skip_motor_map:
            print("0b/5 Gerando mapa BSFC 0D (acoplamento dinamico)...")
            t0 = time.time()
            try:
                from motor_0d import carregar_mapa_bsfc_com_cache
                mapa_bsfc = carregar_mapa_bsfc_com_cache(
                    forcar_regenerar=args.regerar_motor_map, verbose=True)
                bsfc_range = (mapa_bsfc["BSFC_g_kWh"].min(),
                              mapa_bsfc["BSFC_g_kWh"].max())
                print(f"  Mapa BSFC: {len(mapa_bsfc)} pontos, "
                      f"range {bsfc_range[0]:.1f}-{bsfc_range[1]:.1f} g/kWh")
                _timer("mapa BSFC ok", t0)
            except Exception as e:
                print(f"  [aviso] mapa BSFC falhou ({type(e).__name__}: {e}); "
                      f"usando curva U fenomenologica")
                mapa_bsfc = None
        else:
            print("0b/5 Mapa BSFC pulado - usando curva U fenomenologica")

        rodar_pipeline(bsfc_g_kWh=bsfc, co2_g_kWh=co2,
                       nox_g_kWh=nox, fuligem_g_kWh=fuligem,
                       dia_plot=args.dia_plot,
                       modo_rio_negro=not args.no_rio_negro,
                       mapa_bsfc=mapa_bsfc)
    else:
        print("Pipeline principal pulado (--skip-core).")

    rodar_pos_analises(args, co2_g_kWh=co2)

    # MILP integrado (nova formulacao alternativa)
    if args.with_integrado or args.all_analyses:
        _executar_milp_integrado(args)


def _executar_milp_integrado(args):
    """Executa o MILP integrado e exporta tabelas com prints didaticos."""
    print()
    print("=" * 78)
    print("MILP INTEGRADO - capacidades + despacho horario + 4 cenarios climaticos")
    print("=" * 78)
    t0 = time.time()

    from cenarios import construir_cenarios
    from exergoeconomia import ParametrosExergoEconomicos
    from meteorologia import gerar_tmy_manaus
    from otimizacao_integrada import (
        comparar_otimizadores, gerar_tabela_otimizacao_integrada,
        gerar_tabela_participacao_fontes_por_cenario,
        gerar_tabela_participacao_fontes_por_cenario_climatico,
        gerar_tabela_resumo_participacao_fontes, limpar_ruido_dataframe,
        otimizar_integrado,
    )

    cens = construir_cenarios()
    meteo = gerar_tmy_manaus(seed=args.seed)
    if args.no_rio_negro:
        p_eco = ParametrosExergoEconomicos()
        bonus_pr = 1.0
    else:
        p_eco = ParametrosExergoEconomicos.modo_rio_negro()
        bonus_pr = 1.07

    # 1. Otimizar 3 cenarios de demanda (A/B/C)
    resultados = {}
    for cod, cen in cens.items():
        print()
        print(f"Cenario {cod} - {cen.nome}")
        print("Modelo: MILP integrado com cenarios S1-S4")
        r = otimizar_integrado(cen, p_eco, horizonte_anos=15,
                                bonus_PR_fv=bonus_pr, time_limit=180.0,
                                permitir_eolica=True)
        if r.status != "OK":
            print(f"  FALHOU: {r.status}")
            resultados[cod] = r
            continue

        # Prints didaticos para banca
        print(f"Configuracao otima:      {r.config_otima}")
        print(f"Configuracao equivalente: {r.config_equivalente} - {r.config_equivalente_nome}")
        print()
        print("Capacidades:")
        print(f"  FV:                {r.kWp_FV:7.2f} kWp")
        print(f"  BAT:               {r.kWh_BAT:7.2f} kWh ({r.kW_BAT_pot:.2f} kW)")
        print(f"  HID:               {r.kW_HID:7.2f} kW")
        print(f"  EOL:               {r.kW_EOL:7.2f} kW")
        print(f"  Diesel instalado:  {'sim' if r.diesel_instalado_bool else 'nao'} ({r.kW_DSL:.1f} kW)")
        print(f"  Diesel usado:      {'sim' if r.diesel_usado_bool else 'nao'}")
        print()
        print("Energia:")
        print(f"  Atendimento:       {r.atendimento_pct:6.2f}%")
        print(f"  ENS:               {r.ENS_kWh_esperado:8.2f} kWh/ano")
        print(f"  Fracao renovavel:  {r.fracao_renovavel_energia*100:6.2f}% (da energia suprida)")
        print(f"  LCOE anual:        {r.LCOE_R_kWh:6.3f} R$/kWh")
        print(f"  CAPEX total:       R$ {r.capex_total_R:,.0f}")
        if r.participacao:
            p = r.participacao
            print()
            print("Participacao das fontes primarias:")
            print(f"  Solar direta:      {p.solar_direto_pct_demanda:6.2f}%")
            print(f"  Solar via bateria: {p.solar_via_bateria_pct_demanda:6.2f}%")
            print(f"  Solar total:       {p.solar_total_primario_pct_demanda:6.2f}%")
            print(f"  Hidro total:       {p.hidro_total_primario_pct_demanda:6.2f}%")
            print(f"  Eolica total:      {p.eolica_total_primario_pct_demanda:6.2f}%")
            print(f"  Diesel total:      {p.diesel_total_primario_pct_demanda:6.2f}%")
            print(f"  Energia bat path:  {p.bateria_caminho_pct_demanda:6.2f}% (caminho, nao fonte)")
        if r.diesel_instalado_bool and not r.diesel_usado_bool:
            print()
            print("Observacao: Diesel instalado como backup de contingencia,")
            print("            mas nao foi despachado nos cenarios representativos.")
        resultados[cod] = r

    # 2. Exportar tabelas (com limpeza de ruido numerico)
    out_dir = Path(BASE_DIR) / "outputs/tabelas"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_int = limpar_ruido_dataframe(gerar_tabela_otimizacao_integrada(resultados))
    df_int.to_csv(out_dir / "tabela_otimizacao_integrada.csv", index=False)

    df_part = limpar_ruido_dataframe(
        gerar_tabela_participacao_fontes_por_cenario(resultados))
    df_part.to_csv(out_dir / "tabela_participacao_fontes_por_cenario.csv",
                    index=False)

    df_res = limpar_ruido_dataframe(
        gerar_tabela_resumo_participacao_fontes(resultados))
    df_res.to_csv(out_dir / "tabela_resumo_participacao_fontes.csv",
                   index=False)

    # Nova tabela: participacao por cenario climatico (S1-S4)
    df_clim = limpar_ruido_dataframe(
        gerar_tabela_participacao_fontes_por_cenario_climatico(resultados))
    df_clim.to_csv(
        out_dir / "tabela_participacao_fontes_por_cenario_climatico.csv",
        index=False)

    print()
    print("Tabelas geradas em outputs/tabelas/:")
    print("  - tabela_otimizacao_integrada.csv")
    print("  - tabela_participacao_fontes_por_cenario.csv")
    print("  - tabela_resumo_participacao_fontes.csv")
    print("  - tabela_participacao_fontes_por_cenario_climatico.csv (NOVA)")

    # 3. Comparativo completo: 4 formulacoes
    print()
    print("Comparativo sazonal sem R9 x sazonal com R9 x integrado x horario...")
    try:
        df_cmp = comparar_otimizadores(
            cens, meteo, p_eco, horizonte_anos=15, bonus_PR_fv=bonus_pr,
            incluir_horario=False,  # pula 8760h (lento)
            incluir_sazonal_com_r9=True,
            verbose=False,
        )
        df_cmp = limpar_ruido_dataframe(df_cmp)
        df_cmp.to_csv(out_dir / "comparativo_otimizadores.csv", index=False)
        print(f"  - comparativo_otimizadores.csv ({len(df_cmp)} linhas)")
    except Exception as e:
        print(f"  [aviso] comparativo falhou: {type(e).__name__}: {e}")

    _timer("MILP integrado ok", t0)


if __name__ == "__main__":
    main()
