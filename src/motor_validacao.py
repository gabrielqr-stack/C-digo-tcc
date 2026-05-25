"""
motor_validacao.py — Validacao e documentacao do motor 0D MWM D229.6.

Responsabilidades:
  1. Validar P_max, T_max, eta_i e ISFC contra as faixas do dossier.
  2. Computar os 4 indicadores exergeticos do motor (Ex_destruida,
     eta_ex_ciclo, Ex_quimica_kJ_por_ciclo, custo_exergia_R_kWh_ex).
  3. Gerar as 3 figuras:
     - fig_diagrama_pv.png       (P vs V, log-log opcional)
     - fig_diagrama_p_theta.png  (P e T vs theta, eixo duplo)
     - fig_rohr_comparativo.png  (ROHR: Wiebe1 + Wiebe2 + Total)
  4. Salvar tabela de validacao em outputs/tabelas/motor_0d_validacao.csv.

Os indicadores exergeticos sao computados via motor_0d.calcular_analise_exergetica
e calcular_analise_economica e ficam disponiveis para exergoeconomia.py via CSV.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motor_0d import (AnaliseCompleta, AnaliseEconomica, AnaliseExergetica,
                      ParametrosCombustao, ParametrosCombustivel,
                      ParametrosEconomicos, ParametrosExergeticos,
                      ParametrosMotor,
                      calcular_analise_economica,
                      calcular_analise_exergetica,
                      fracao_queimada_dupla_wiebe, simular_motor_nominal)


FAIXAS_ACEITACAO = {
    "p_max_bar": (70.0, 90.0),
    "T_max_K": (1800.0, 2200.0),
    "eta_i_percent": (38.0, 44.0),
    "ISFC_g_kWh": (200.0, 260.0),
}


@dataclass
class ValidacaoMotor:
    res: AnaliseCompleta
    ex: AnaliseExergetica
    econ: AnaliseEconomica
    ISFC_g_kWh: float
    Ex_quimica_kJ_por_ciclo: float
    custo_exergia_motor_R_kWh_ex: float
    status_por_criterio: Dict[str, Tuple[bool, float, Tuple[float, float]]]
    todos_ok: bool


def validar_criterios(res: AnaliseCompleta) -> Dict[str, Tuple[bool, float, Tuple[float, float]]]:
    isfc = res.bsfc_g_kWh * res.eta_m_percent / 100.0
    valores = {
        "p_max_bar": res.p_max_bar,
        "T_max_K": res.T_max_K,
        "eta_i_percent": res.eta_i_percent,
        "ISFC_g_kWh": isfc,
    }
    out: Dict[str, Tuple[bool, float, Tuple[float, float]]] = {}
    for nome, (lo, hi) in FAIXAS_ACEITACAO.items():
        v = valores[nome]
        ok = lo <= v <= hi
        out[nome] = (ok, v, (lo, hi))
    return out


def _figura_diagrama_pv(res: AnaliseCompleta, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    V_cm3 = res.V_ciclo_m3 * 1e6
    P_bar = res.P_ciclo_Pa / 1e5
    axes[0].plot(V_cm3, P_bar, color="#1f4e79", lw=1.6)
    axes[0].fill(V_cm3, P_bar, alpha=0.12, color="#1f4e79")
    axes[0].set_xlabel("Volume do cilindro (cm$^3$)")
    axes[0].set_ylabel("Pressao (bar)")
    axes[0].set_title(f"Diagrama P-V (escala linear)\n"
                      f"P_max = {res.p_max_bar:.1f} bar, IMEP = {res.IMEP_bar:.2f} bar")
    axes[0].grid(alpha=0.35)
    axes[0].axhline(res.p_max_bar, color="#c44e52", ls="--", lw=0.8, alpha=0.6)

    axes[1].loglog(V_cm3, P_bar, color="#1f4e79", lw=1.6)
    axes[1].set_xlabel("Volume do cilindro (cm$^3$, log)")
    axes[1].set_ylabel("Pressao (bar, log)")
    axes[1].set_title("Diagrama P-V (log-log)\nPolitropicos: compressao e expansao")
    axes[1].grid(which="both", alpha=0.3)

    fig.suptitle("MWM D229.6 — ciclo 0D", fontweight="bold", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _figura_diagrama_p_theta(res: AnaliseCompleta, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    theta = res.Theta_ciclo_deg
    P_bar = res.P_ciclo_Pa / 1e5
    T_K = res.T_ciclo_K

    l1 = ax1.plot(theta, P_bar, color="#1f4e79", lw=1.6, label="Pressao")
    ax1.set_xlabel(r"Angulo de manivela $\theta$ (graus, 0 = PMS)")
    ax1.set_ylabel("Pressao (bar)", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")
    ax1.axvline(0.0, color="gray", ls=":", lw=0.6, alpha=0.6)
    ax1.axvline(-23.0, color="#d08770", ls="--", lw=0.8, alpha=0.5,
                label="Injecao (bico) -23")
    ax1.axvline(-8.0, color="#a3be8c", ls="--", lw=0.8, alpha=0.6,
                label=r"Inicio combustao $\theta_{inj}$=-8")
    ax1.axvline(res.theta_p_max_deg, color="#c44e52", ls=":", lw=0.8, alpha=0.6,
                label=fr"$\theta_{{P_{{max}}}}$={res.theta_p_max_deg:.1f}")
    ax1.set_xlim(-180, 180)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    l2 = ax2.plot(theta, T_K, color="#c44e52", lw=1.2, ls="--", label="Temperatura")
    ax2.set_ylabel("Temperatura (K)", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")

    linhas = l1 + l2
    labels = [l.get_label() for l in linhas]
    ax1.legend(linhas, labels, loc="upper left", fontsize=8)
    ax1.set_title(f"MWM D229.6 — Diagrama P-$\\theta$ e T-$\\theta$\n"
                  f"P_max={res.p_max_bar:.1f} bar @ {res.theta_p_max_deg:.1f}deg  |  "
                  f"T_max={res.T_max_K:.0f} K",
                  fontweight="bold", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _figura_rohr_comparativo(res: AnaliseCompleta, out_path: Path) -> None:
    theta = res.Theta_ciclo_deg
    comb = ParametrosCombustao()
    xb = np.array([fracao_queimada_dupla_wiebe(t, comb) for t in theta])
    rohr_total = np.gradient(xb, theta)

    def wiebe_unico(theta_v, tinj, a, m, dur, beta):
        rel = theta_v - tinj
        out = np.zeros_like(theta_v)
        mask = rel >= 0
        ksi = np.minimum(rel[mask] / dur, 1.0)
        out[mask] = beta * (1.0 - np.exp(-a * ksi ** (m + 1)))
        return out

    xb1 = wiebe_unico(theta, comb.theta_inj, comb.a_wiebe1,
                      comb.m_wiebe1, comb.duracao_comb1, comb.beta1)
    xb2 = wiebe_unico(theta, comb.theta_inj, comb.a_wiebe2,
                      comb.m_wiebe2, comb.duracao_comb2, comb.beta2)
    rohr1 = np.gradient(xb1, theta)
    rohr2 = np.gradient(xb2, theta)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)

    mask = (theta >= -30) & (theta <= 80)
    axes[0].plot(theta[mask], rohr_total[mask], color="black", lw=2.0,
                 label="Total (Wiebe dupla)")
    axes[0].plot(theta[mask], rohr1[mask], color="#c44e52", lw=1.3, ls="--",
                 label=f"Wiebe 1 (pre-mistura, $\\beta_1$={comb.beta1:.2f})")
    axes[0].plot(theta[mask], rohr2[mask], color="#4c72b0", lw=1.3, ls="--",
                 label=f"Wiebe 2 (difusao, $\\beta_2$={comb.beta2:.2f})")
    axes[0].axvline(0.0, color="gray", ls=":", lw=0.6, alpha=0.5)
    axes[0].axvline(comb.theta_inj, color="#a3be8c", ls="--", lw=0.8, alpha=0.5,
                    label=f"Inicio $\\theta_{{inj}}$={comb.theta_inj}")
    axes[0].set_xlabel(r"$\theta$ (graus)")
    axes[0].set_ylabel(r"ROHR normalizada $dx_b/d\theta$ (1/deg)")
    axes[0].set_title("Taxa de liberacao de calor (ROHR) — decomposicao")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(theta[mask], xb[mask], color="black", lw=1.8, label="Total $x_b$")
    axes[1].plot(theta[mask], xb1[mask], color="#c44e52", lw=1.2, ls="--",
                 label="Pre-mistura")
    axes[1].plot(theta[mask], xb2[mask], color="#4c72b0", lw=1.2, ls="--",
                 label="Difusao")
    axes[1].axhline(1.0, color="gray", ls=":", lw=0.5, alpha=0.5)
    axes[1].axvline(comb.theta_inj, color="#a3be8c", ls="--", lw=0.8, alpha=0.5)
    axes[1].set_xlabel(r"$\theta$ (graus)")
    axes[1].set_ylabel(r"Fracao queimada $x_b$ (-)")
    axes[1].set_title("Perfil de combustao cumulativa")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    fig.suptitle("MWM D229.6 — Analise de combustao (ROHR comparativo)",
                 fontweight="bold", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def gerar_figuras_motor(res: AnaliseCompleta, base_dir: str) -> Dict[str, str]:
    dir_fig = Path(base_dir) / "outputs" / "figuras"
    dir_fig.mkdir(parents=True, exist_ok=True)
    paths = {
        "pv": dir_fig / "fig_diagrama_pv.png",
        "ptheta": dir_fig / "fig_diagrama_p_theta.png",
        "rohr": dir_fig / "fig_rohr_comparativo.png",
    }
    _figura_diagrama_pv(res, paths["pv"])
    _figura_diagrama_p_theta(res, paths["ptheta"])
    _figura_rohr_comparativo(res, paths["rohr"])
    return {k: str(p) for k, p in paths.items()}


def calcular_indicadores_exergeticos_motor(
    res: AnaliseCompleta,
) -> Dict[str, float]:
    """Calcula os 4 indicadores exergeticos requeridos.

    Retorna:
      Ex_destruida_cilindro_kW
      eta_ex_ciclo_percent
      Ex_quimica_kJ_por_ciclo
      custo_exergia_motor_R_kWh_ex
    """
    comb_params = ParametrosCombustivel()
    ex_params = ParametrosExergeticos()
    eco_params = ParametrosEconomicos()

    ex = calcular_analise_exergetica(res, comb_params, ex_params)
    econ = calcular_analise_economica(res, ex, eco_params,
                                      res_1lei_baseline=res)

    motor_ref = ParametrosMotor()
    cps_cil = motor_ref.rotacao / 120.0 * motor_ref.n_cilindros
    Ex_quimica_kJ_por_ciclo = (ex.Ex_fuel_kW / cps_cil)

    if ex.Ex_produto_kW > 0:
        custo_R_h = econ.Custo_Operacional_Total_R_h
        energia_exergetica_kWh_h = ex.Ex_produto_kW
        custo_exergia = custo_R_h / energia_exergetica_kWh_h
    else:
        custo_exergia = 0.0

    return {
        "Ex_destruida_cilindro_kW": ex.Ex_destruida_kW,
        "eta_ex_ciclo_percent": ex.eta_exergetica_percent,
        "Ex_quimica_kJ_por_ciclo": Ex_quimica_kJ_por_ciclo,
        "custo_exergia_motor_R_kWh_ex": custo_exergia,
        "Ex_fuel_kW": ex.Ex_fuel_kW,
        "Ex_produto_kW": ex.Ex_produto_kW,
        "Ex_Qparede_kW": ex.Ex_Qparede_kW,
        "Ex_escape_kW": ex.Ex_escape_kW,
        "Custo_combustivel_R_h": econ.Custo_fuel_R_h,
        "Custo_destruicao_R_h": econ.Custo_destruicao_R_h,
        "Custo_ambiental_R_h": econ.Custo_ambiental_Total_R_h,
        "_AnaliseExergetica": ex,
        "_AnaliseEconomica": econ,
    }


def salvar_csv_validacao(val: ValidacaoMotor, base_dir: str) -> str:
    dir_tab = Path(base_dir) / "outputs" / "tabelas"
    dir_tab.mkdir(parents=True, exist_ok=True)
    out = dir_tab / "motor_0d_validacao.csv"
    r = val.res
    linhas = [
        {"indicador": "P_max_bar", "valor": r.p_max_bar,
         "faixa_min": 70, "faixa_max": 90, "status": "OK" if val.status_por_criterio["p_max_bar"][0] else "FORA"},
        {"indicador": "T_max_K", "valor": r.T_max_K,
         "faixa_min": 1800, "faixa_max": 2200, "status": "OK" if val.status_por_criterio["T_max_K"][0] else "FORA"},
        {"indicador": "eta_i_percent", "valor": r.eta_i_percent,
         "faixa_min": 38, "faixa_max": 44, "status": "OK" if val.status_por_criterio["eta_i_percent"][0] else "FORA"},
        {"indicador": "ISFC_g_kWh", "valor": val.ISFC_g_kWh,
         "faixa_min": 200, "faixa_max": 260, "status": "OK" if val.status_por_criterio["ISFC_g_kWh"][0] else "FORA"},
        {"indicador": "BSFC_g_kWh", "valor": r.bsfc_g_kWh,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "Potencia_eixo_kW", "valor": r.potencia_kW,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "Torque_Nm", "valor": r.torque_Nm,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "eta_brake_percent", "valor": r.eficiencia_termica,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "eta_m_percent", "valor": r.eta_m_percent,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "IMEP_bar", "valor": r.IMEP_bar,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "BMEP_bar", "valor": r.BMEP_bar,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "FMEP_bar", "valor": r.FMEP_bar,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "Q_parede_percent", "valor": r.perda_termica_percent,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "NOx_ppm", "valor": r.NOx_ppm,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "CO2_g_kWh", "valor": r.CO2_g_kWh,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        {"indicador": "theta_p_max_deg", "valor": r.theta_p_max_deg,
         "faixa_min": None, "faixa_max": None, "status": "informativo"},
        # Exergeticos
        {"indicador": "Ex_destruida_cilindro_kW", "valor": val.ex.Ex_destruida_kW,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "eta_ex_ciclo_percent", "valor": val.ex.eta_exergetica_percent,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "Ex_quimica_kJ_por_ciclo", "valor": val.Ex_quimica_kJ_por_ciclo,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "custo_exergia_motor_R_kWh_ex", "valor": val.custo_exergia_motor_R_kWh_ex,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "Ex_fuel_kW", "valor": val.ex.Ex_fuel_kW,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "Ex_produto_kW", "valor": val.ex.Ex_produto_kW,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "Ex_Qparede_kW", "valor": val.ex.Ex_Qparede_kW,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
        {"indicador": "Ex_escape_kW", "valor": val.ex.Ex_escape_kW,
         "faixa_min": None, "faixa_max": None, "status": "exergetico"},
    ]
    df = pd.DataFrame(linhas)
    df.to_csv(out, index=False)
    return str(out)


def validar_motor_completo(res: AnaliseCompleta, base_dir: str) -> ValidacaoMotor:
    """Executa validacao + figuras + CSV + indicadores exergeticos."""
    status = validar_criterios(res)
    ISFC = res.bsfc_g_kWh * res.eta_m_percent / 100.0
    ind_ex = calcular_indicadores_exergeticos_motor(res)
    val = ValidacaoMotor(
        res=res,
        ex=ind_ex["_AnaliseExergetica"],
        econ=ind_ex["_AnaliseEconomica"],
        ISFC_g_kWh=ISFC,
        Ex_quimica_kJ_por_ciclo=ind_ex["Ex_quimica_kJ_por_ciclo"],
        custo_exergia_motor_R_kWh_ex=ind_ex["custo_exergia_motor_R_kWh_ex"],
        status_por_criterio=status,
        todos_ok=all(s[0] for s in status.values()),
    )
    gerar_figuras_motor(res, base_dir)
    salvar_csv_validacao(val, base_dir)
    return val


def imprimir_validacao(val: ValidacaoMotor) -> None:
    r = val.res
    print("\n" + "=" * 78)
    print("VALIDACAO MOTOR 0D — MWM D229.6 (aspirado, 2000 RPM, diesel S10 puro)")
    print("=" * 78)
    print(f"{'Indicador':<26s} {'Valor':>10s}   {'Faixa':>14s}   Status")
    print("-" * 78)
    mapa = [
        ("P_max (bar)", "p_max_bar", r.p_max_bar),
        ("T_max (K)", "T_max_K", r.T_max_K),
        ("eta_i indicada (%)", "eta_i_percent", r.eta_i_percent),
        ("ISFC (g/kWh)", "ISFC_g_kWh", val.ISFC_g_kWh),
    ]
    for label, chave, v in mapa:
        ok, _, (lo, hi) = val.status_por_criterio[chave]
        marca = "OK" if ok else "FORA"
        print(f"{label:<26s} {v:>10.2f}   [{lo:>5.0f}, {hi:>5.0f}]   {marca}")
    print("-" * 78)
    print(f"BSFC={r.bsfc_g_kWh:.1f} g/kWh  Potencia={r.potencia_kW:.1f} kW  "
          f"Torque={r.torque_Nm:.0f} Nm  eta_brake={r.eficiencia_termica:.2f}%  "
          f"eta_m={r.eta_m_percent:.2f}%")
    print(f"IMEP={r.IMEP_bar:.2f}  BMEP={r.BMEP_bar:.2f}  FMEP={r.FMEP_bar:.2f} bar")
    print(f"NOx={r.NOx_ppm:.1f} ppm  CO2={r.CO2_g_kWh:.1f} g/kWh  "
          f"Q_parede/Q_in={r.perda_termica_percent:.1f}%  theta@Pmax={r.theta_p_max_deg:.1f}deg")

    print("\n" + "-" * 78)
    print("INDICADORES EXERGETICOS DO MOTOR (alimentados em exergoeconomia.py)")
    print("-" * 78)
    print(f"  1) Ex_destruida no cilindro:       {val.ex.Ex_destruida_kW:8.2f} kW")
    print(f"  2) eta_ex do ciclo diesel:         {val.ex.eta_exergetica_percent:8.2f} %")
    print(f"  3) Ex_quimica do combustivel:      {val.Ex_quimica_kJ_por_ciclo:8.2f} kJ/ciclo")
    print(f"  4) custo_exergia motor:            {val.custo_exergia_motor_R_kWh_ex:8.2f} R$/kWh_ex")
    print(f"\n  (Ex_fuel={val.ex.Ex_fuel_kW:.2f} kW  Ex_produto={val.ex.Ex_produto_kW:.2f} kW  "
          f"Ex_Qparede={val.ex.Ex_Qparede_kW:.2f} kW  Ex_escape={val.ex.Ex_escape_kW:.2f} kW)")
    print(f"\n  Veredito: {'TODOS OS 4 CRITERIOS DENTRO DA FAIXA' if val.todos_ok else 'UM OU MAIS CRITERIOS FORA'}")
    print("=" * 78)


if __name__ == "__main__":
    base_dir = str(Path(__file__).resolve().parent.parent)
    res = simular_motor_nominal()
    val = validar_motor_completo(res, base_dir)
    imprimir_validacao(val)
