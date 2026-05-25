"""
motor_extensoes.py — Analises adicionais do motor 0D MWM D229.6.

Contem 3 estudos avancados que complementam o motor_validacao.py:

  1. CURVA DE CARGA: BSFC, eficiencia, NOx e P_max em funcao da carga (10-100 %).
     Justifica fisicamente a logica do nivelamento de carga via bateria
     (curva em U do BSFC tipica de motores diesel).

  2. DECOMPOSICAO DE EXERGIA: 5 destinos da exergia do combustivel
     (eixo util, escape, parede, atrito, destruicao na combustao).
     Mostra ONDE o motor perde exergia, alem de quanto.

  3. SENSIBILIDADE: impacto de +/- 20 % nos parametros calibrados
     (Wiebe duracoes, beta1, theta_inj) sobre BSFC, P_max e eta_brake.
     Demonstra robustez da calibracao.

Saidas: 3 figuras PNG + 3 CSVs em outputs/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motor_0d import (AnaliseCompleta, ParametrosCombustao,
                      ParametrosCombustivel, ParametrosExergeticos,
                      ParametrosMotor, SimuladorMotorDiesel,
                      T_PAREDE,
                      calcular_analise_exergetica, calcular_volume,
                      cylinder_area, fracao_queimada_dupla_wiebe,
                      woschni_heat_transfer_coeff)


# ---------------------------------------------------------------------------
# 1. CURVA DE CARGA
# ---------------------------------------------------------------------------
def rodar_curva_carga(base_dir: str, verbose: bool = True) -> pd.DataFrame:
    """Varre 6 pontos de carga (lambda_ar de 1,1 a 4,0) e gera a curva
    BSFC/eta/NOx/P_max em funcao do percentual de carga.

    Tempo: ~1-3 minutos (6 simulacoes Cantera).
    Saidas: outputs/figuras/fig_curva_carga_motor.png
            outputs/tabelas/motor_curva_carga.csv
    """
    motor = ParametrosMotor()
    combustao = ParametrosCombustao()

    # 6 pontos cobrindo 100 % -> ~20 % de carga
    pontos_lambda = [1.10, 1.30, 1.60, 2.00, 2.80, 4.00]

    if verbose:
        print(f"  [curva-carga] rodando {len(pontos_lambda)} pontos lambda...")

    resultados: List[Dict] = []
    for i, lam in enumerate(pontos_lambda, 1):
        comb = ParametrosCombustivel(lambda_ar=lam)
        try:
            sim = SimuladorMotorDiesel(motor, comb, combustao)
            r = sim.analisar_desempenho_e_emissoes(d_theta=0.5)
            resultados.append({
                "lambda_ar": lam,
                "potencia_kW": r.potencia_kW,
                "torque_Nm": r.torque_Nm,
                "BSFC_g_kWh": r.bsfc_g_kWh,
                "eta_brake_pct": r.eficiencia_termica,
                "eta_i_pct": r.eta_i_percent,
                "eta_m_pct": r.eta_m_percent,
                "NOx_ppm": r.NOx_ppm,
                "P_max_bar": r.p_max_bar,
                "T_max_K": r.T_max_K,
                "IMEP_bar": r.IMEP_bar,
                "BMEP_bar": r.BMEP_bar,
                "perda_termica_pct": r.perda_termica_percent,
            })
            if verbose:
                print(f"    [{i}/{len(pontos_lambda)}] lambda={lam:.2f}  "
                      f"P={r.potencia_kW:5.1f} kW  BSFC={r.bsfc_g_kWh:5.1f} g/kWh  "
                      f"eta={r.eficiencia_termica:4.1f}%  NOx={r.NOx_ppm:.0f} ppm")
        except Exception as exc:
            if verbose:
                print(f"    [{i}/{len(pontos_lambda)}] lambda={lam:.2f}  FALHOU: {exc}")

    df = pd.DataFrame(resultados)
    if df.empty:
        raise RuntimeError("Curva de carga: nenhum ponto convergiu.")

    # Normaliza % de carga em relacao ao ponto de maior potencia
    p_max = df["potencia_kW"].max()
    df["carga_pct"] = (df["potencia_kW"] / p_max * 100).round(1)

    # Reordena por carga crescente para o plot
    df = df.sort_values("carga_pct").reset_index(drop=True)

    # CSV
    csv_path = Path(base_dir) / "outputs/tabelas/motor_curva_carga.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Figura — 4 paineis
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    x = df["carga_pct"].values

    # (1) BSFC — curva em U
    axes[0, 0].plot(x, df["BSFC_g_kWh"], "o-", color="#1f4e79", lw=2, markersize=8)
    bsfc_min_idx = df["BSFC_g_kWh"].idxmin()
    axes[0, 0].scatter([df.loc[bsfc_min_idx, "carga_pct"]],
                       [df.loc[bsfc_min_idx, "BSFC_g_kWh"]],
                       color="#c62828", s=140, zorder=5,
                       label=f'minimo @ {df.loc[bsfc_min_idx, "carga_pct"]:.0f}%')
    axes[0, 0].set_xlabel("Carga (% da potencia maxima)")
    axes[0, 0].set_ylabel("BSFC (g/kWh)")
    axes[0, 0].set_title("Consumo especifico - curva em 'U'")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right")

    # (2) Eficiencias
    axes[0, 1].plot(x, df["eta_i_pct"], "s-", color="#1565c0", lw=2,
                    markersize=8, label="eta_i (indicada)")
    axes[0, 1].plot(x, df["eta_brake_pct"], "o-", color="#2e7d32", lw=2,
                    markersize=8, label="eta_brake (eixo)")
    axes[0, 1].set_xlabel("Carga (% da potencia maxima)")
    axes[0, 1].set_ylabel("Eficiencia (%)")
    axes[0, 1].set_title("Eficiencias termicas")
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(alpha=0.3)

    # (3) NOx
    axes[1, 0].plot(x, df["NOx_ppm"], "o-", color="#c62828", lw=2, markersize=8)
    axes[1, 0].set_xlabel("Carga (% da potencia maxima)")
    axes[1, 0].set_ylabel("NOx (ppm)")
    axes[1, 0].set_title("Emissao de NOx (Zeldovich)")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].set_yscale("log")

    # (4) P_max + T_max
    ax_p = axes[1, 1]
    ax_p.plot(x, df["P_max_bar"], "o-", color="#6a1b9a", lw=2,
              markersize=8, label="P_max")
    ax_p.set_xlabel("Carga (% da potencia maxima)")
    ax_p.set_ylabel("P_max (bar)", color="#6a1b9a")
    ax_p.tick_params(axis="y", labelcolor="#6a1b9a")
    ax_p.grid(alpha=0.3)

    ax_t = ax_p.twinx()
    ax_t.plot(x, df["T_max_K"], "s--", color="#ef6c00", lw=1.6,
              markersize=7, label="T_max")
    ax_t.set_ylabel("T_max (K)", color="#ef6c00")
    ax_t.tick_params(axis="y", labelcolor="#ef6c00")

    ax_p.set_title("Pressao e temperatura maximas")
    lines = ax_p.lines + ax_t.lines
    ax_p.legend(lines, [l.get_label() for l in lines], loc="lower right")

    fig.suptitle(f"MWM D229.6 — Curva de carga ({len(df)} pontos, "
                 f"{p_max:.0f} kW @ 100%)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig_path = Path(base_dir) / "outputs/figuras/fig_curva_carga_motor.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [curva-carga] OK -> {fig_path.name}")
    return df


# ---------------------------------------------------------------------------
# 2. DECOMPOSICAO DE EXERGIA
# ---------------------------------------------------------------------------
def decompor_exergia(res: AnaliseCompleta, base_dir: str,
                     verbose: bool = True) -> pd.DataFrame:
    """Decompoe Ex_combustivel em 5 destinos: eixo, escape, Q_parede,
    atrito, destruicao na combustao.

    Saidas: outputs/figuras/fig_decomposicao_exergia_motor.png
            outputs/tabelas/motor_balanco_exergetico.csv
    """
    if verbose:
        print("  [exergia] decompondo balanco exergetico...")

    comb_params = ParametrosCombustivel()
    ex_params = ParametrosExergeticos()
    ex = calcular_analise_exergetica(res, comb_params, ex_params)

    # Calcula Ex_atrito a partir do FMEP
    motor = ParametrosMotor()
    cps = motor.rotacao / 120.0  # ciclos/s
    V_d = motor.volume_deslocado
    W_atrito_J_ciclo_cil = res.FMEP_bar * 1e5 * V_d
    P_atrito_kW = W_atrito_J_ciclo_cil * cps * motor.n_cilindros / 1000.0
    Ex_atrito_kW = P_atrito_kW  # toda potencia de atrito vira calor de baixa T

    # O restante da Ex_destruida e atribuido a irreversibilidade da combustao
    Ex_dest_combustao_kW = max(ex.Ex_destruida_kW - Ex_atrito_kW, 0.0)

    # Tabela
    componentes = [
        ("Ex_combustivel (input)",    ex.Ex_fuel_kW),
        ("Ex_eixo (util)",            ex.Ex_produto_kW),
        ("Ex_escape (perdida)",       ex.Ex_escape_kW),
        ("Ex_Qparede (perdida)",      ex.Ex_Qparede_kW),
        ("Ex_atrito (destruida)",     Ex_atrito_kW),
        ("Ex_dest_combustao (destr)", Ex_dest_combustao_kW),
    ]
    df = pd.DataFrame(componentes, columns=["componente", "kW"])
    df["percent_Ex_fuel"] = df["kW"] / ex.Ex_fuel_kW * 100

    csv_path = Path(base_dir) / "outputs/tabelas/motor_balanco_exergetico.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Figura — pizza + barra empilhada horizontal
    labels = ["Eixo (util)", "Escape", "Q_parede", "Atrito", "Dest. comb."]
    valores = [ex.Ex_produto_kW, ex.Ex_escape_kW, ex.Ex_Qparede_kW,
               Ex_atrito_kW, Ex_dest_combustao_kW]
    cores = ["#2e7d32", "#ef6c00", "#0277bd", "#6a1b9a", "#c62828"]
    pcts = [v / ex.Ex_fuel_kW * 100 for v in valores]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # (1) Pizza
    wedges, _, autotexts = axes[0].pie(
        valores,
        labels=[f"{lab}\n{p:.1f}%" for lab, p in zip(labels, pcts)],
        colors=cores, startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        autopct="", textprops={"fontsize": 9},
    )
    axes[0].set_title(
        f"Decomposicao da Exergia\n"
        f"Ex_combustivel = {ex.Ex_fuel_kW:.1f} kW (100%)",
        fontweight="bold",
    )

    # (2) Barra empilhada horizontal — cascata
    cumul = 0.0
    for lab, pct, cor in zip(labels, pcts, cores):
        axes[1].barh(0, pct, left=cumul, color=cor, edgecolor="white",
                     linewidth=2, label=f"{lab} ({pct:.1f}%)")
        if pct > 4:
            axes[1].text(cumul + pct / 2, 0, f"{pct:.1f}%",
                         ha="center", va="center", color="white",
                         fontweight="bold", fontsize=10)
        cumul += pct
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(-0.5, 0.5)
    axes[1].set_xlabel("% da Ex_combustivel")
    axes[1].set_yticks([])
    axes[1].set_title("Cascata exergetica\n(da entrada ate os destinos)",
                      fontweight="bold")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.45),
                   ncol=3, fontsize=9)
    axes[1].grid(alpha=0.3, axis="x")

    fig.suptitle("MWM D229.6 — Balanco exergetico no ponto nominal",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fig_path = Path(base_dir) / "outputs/figuras/fig_decomposicao_exergia_motor.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [exergia] OK -> {fig_path.name}")
        print(f"    eixo={pcts[0]:.1f}%  escape={pcts[1]:.1f}%  "
              f"Qparede={pcts[2]:.1f}%  atrito={pcts[3]:.1f}%  "
              f"dest_comb={pcts[4]:.1f}%")
    return df


# ---------------------------------------------------------------------------
# 3. SENSIBILIDADE
# ---------------------------------------------------------------------------
def rodar_sensibilidade(base_dir: str, delta: float = 0.20,
                         verbose: bool = True) -> pd.DataFrame:
    """Sensibilidade dos parametros calibrados (+/- delta = 20%) sobre os
    indicadores principais (BSFC, P_max, T_max, eta_brake).

    Tempo: ~1.5-4 minutos (1 baseline + 8 perturbacoes = 9 simulacoes).
    Saidas: outputs/figuras/fig_sensibilidade_motor.png
            outputs/tabelas/motor_sensibilidade.csv
    """
    motor = ParametrosMotor()
    comb_fuel = ParametrosCombustivel()

    if verbose:
        print(f"  [sensibilidade] rodando baseline + 8 perturbacoes (+/- {delta:.0%})...")

    # Baseline
    sim_base = SimuladorMotorDiesel(motor, comb_fuel, ParametrosCombustao())
    res_base = sim_base.analisar_desempenho_e_emissoes(d_theta=0.5)

    base_metrics = {
        "BSFC": res_base.bsfc_g_kWh,
        "P_max": res_base.p_max_bar,
        "T_max": res_base.T_max_K,
        "eta_brake": res_base.eficiencia_termica,
    }

    parametros_base = {
        "duracao_comb1": 20.0,
        "duracao_comb2": 45.0,
        "beta1": 0.30,
        "theta_inj": -8.0,
    }

    resultados = [{
        "parametro": "baseline", "valor_base": "-", "valor_pert": "-",
        "delta_pct": 0.0,
        **base_metrics,
        "delta_BSFC_pct": 0.0, "delta_Pmax_pct": 0.0,
        "delta_Tmax_pct": 0.0, "delta_eta_pct": 0.0,
    }]

    for nome_p, valor_base in parametros_base.items():
        for sinal in (-delta, +delta):
            valor_novo = valor_base * (1 + sinal)
            comb = ParametrosCombustao()
            setattr(comb, nome_p, valor_novo)
            try:
                sim = SimuladorMotorDiesel(motor, comb_fuel, comb)
                r = sim.analisar_desempenho_e_emissoes(d_theta=0.5)
                resultados.append({
                    "parametro": nome_p,
                    "valor_base": valor_base, "valor_pert": valor_novo,
                    "delta_pct": sinal * 100,
                    "BSFC": r.bsfc_g_kWh, "P_max": r.p_max_bar,
                    "T_max": r.T_max_K, "eta_brake": r.eficiencia_termica,
                    "delta_BSFC_pct": (r.bsfc_g_kWh - base_metrics["BSFC"])
                                       / base_metrics["BSFC"] * 100,
                    "delta_Pmax_pct": (r.p_max_bar - base_metrics["P_max"])
                                       / base_metrics["P_max"] * 100,
                    "delta_Tmax_pct": (r.T_max_K - base_metrics["T_max"])
                                       / base_metrics["T_max"] * 100,
                    "delta_eta_pct": (r.eficiencia_termica - base_metrics["eta_brake"])
                                      / base_metrics["eta_brake"] * 100,
                })
                if verbose:
                    print(f"    {nome_p} {sinal:+.0%}: BSFC {r.bsfc_g_kWh:.1f} g/kWh "
                          f"(d={(r.bsfc_g_kWh - base_metrics['BSFC'])/base_metrics['BSFC']*100:+.1f}%)")
            except Exception as exc:
                if verbose:
                    print(f"    {nome_p} {sinal:+.0%}: FALHOU ({exc})")

    df = pd.DataFrame(resultados)

    csv_path = Path(base_dir) / "outputs/tabelas/motor_sensibilidade.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Figura — tornado de 3 metricas
    nao_base = df[df["parametro"] != "baseline"]
    if nao_base.empty:
        if verbose:
            print("  [sensibilidade] nenhuma perturbacao convergiu — pulando figura")
        return df

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    metricas = [
        ("delta_BSFC_pct", "BSFC", "#1f4e79"),
        ("delta_Pmax_pct", "P_max", "#c62828"),
        ("delta_eta_pct", "eta_brake", "#2e7d32"),
    ]

    params_unicos = list(parametros_base.keys())
    y_pos = np.arange(len(params_unicos))

    for ax, (col, titulo, cor) in zip(axes, metricas):
        for i, p in enumerate(params_unicos):
            sub = nao_base[nao_base["parametro"] == p]
            for _, row in sub.iterrows():
                v = row[col]
                ax.barh(i, v, color=cor,
                        alpha=0.55 if row["delta_pct"] < 0 else 0.95,
                        edgecolor="black", linewidth=0.5)
                ha = "left" if v >= 0 else "right"
                offset = 0.3 if v >= 0 else -0.3
                ax.text(v + offset, i, f"{row['delta_pct']:+.0f}%",
                        va="center", ha=ha, fontsize=8, color="black")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(params_unicos)
        ax.set_xlabel(f"Delta {titulo} (%)")
        ax.set_title(f"Sensibilidade de {titulo}")
        ax.axvline(0, color="black", lw=0.8)
        ax.grid(alpha=0.3, axis="x")

    fig.suptitle(f"MWM D229.6 — Sensibilidade dos parametros calibrados "
                 f"(+/- {delta:.0%})\n"
                 f"barra clara = -{delta:.0%}, barra escura = +{delta:.0%}",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    fig_path = Path(base_dir) / "outputs/figuras/fig_sensibilidade_motor.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [sensibilidade] OK -> {fig_path.name}")
    return df


# ---------------------------------------------------------------------------
# 4. PERFIL DE TROCA TERMICA (Woschni h_c e Q_wall acumulado)
# ---------------------------------------------------------------------------
def gerar_perfil_troca_termica(res: AnaliseCompleta, base_dir: str,
                                verbose: bool = True) -> Dict[str, np.ndarray]:
    """Reconstroi h_c(theta) e Q_wall_acumulado(theta) pos-simulacao,
    usando os arrays P, T, V do ciclo nominal e as mesmas equacoes de
    Woschni do simulador.

    Saida: outputs/figuras/fig_troca_termica_motor.png
    """
    if verbose:
        print("  [troca-termica] reconstruindo h_c(theta) e Q_wall(theta)...")

    motor = ParametrosMotor()
    combustao = ParametrosCombustao()
    theta = res.Theta_ciclo_deg
    P = res.P_ciclo_Pa
    T = res.T_ciclo_K
    V = res.V_ciclo_m3
    n = len(theta)

    V_c = calcular_volume(0.0, motor)
    U_p = motor.velocidade_media_pistao
    omega = motor.rotacao * np.pi / 30.0
    d_theta = float(theta[1] - theta[0])
    dt = np.radians(d_theta) / omega

    # Recomputa fracao queimada para detectar combustao ativa
    xb = np.array([fracao_queimada_dupla_wiebe(t, combustao) for t in theta])
    dx = np.zeros_like(xb); dx[1:] = np.diff(xb)
    Q_total = res.Q_total_J
    dQ_comb = dx * Q_total
    is_comb_vec = (dQ_comb / dt) > 1e3

    h_c_vec = np.zeros(n)
    Q_wall_acum_vec = np.zeros(n)
    Q_wall_acum = 0.0

    for i in range(1, n):
        A_ht = cylinder_area(motor.diametro, V[i - 1], V_c)
        h_c = woschni_heat_transfer_coeff(P[i - 1], T[i - 1], U_p,
                                            motor.diametro,
                                            bool(is_comb_vec[i]))
        h_c_vec[i] = h_c
        dQ_wall = max(h_c * A_ht * (T[i - 1] - T_PAREDE) * dt, 0.0)
        Q_wall_acum += dQ_wall
        Q_wall_acum_vec[i] = Q_wall_acum

    # === Figura: 2 paineis ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (1) h_c(theta) — escala log devido a variacao grande
    mask = (theta >= -180) & (theta <= 180)
    axes[0].semilogy(theta[mask], h_c_vec[mask] / 1000.0,
                     color="#c62828", lw=1.6)
    axes[0].axvline(0, color="gray", ls=":", lw=0.7, alpha=0.6,
                    label="PMS")
    axes[0].axvline(combustao.theta_inj, color="#a3be8c", ls="--",
                    lw=0.8, alpha=0.6,
                    label=f"inicio combustao theta_inj={combustao.theta_inj}")
    # Marca regiao de combustao ativa
    onde_comb = np.where(is_comb_vec)[0]
    if len(onde_comb) > 0:
        axes[0].axvspan(theta[onde_comb[0]], theta[onde_comb[-1]],
                        color="#fbc02d", alpha=0.15,
                        label="combustao ativa (Woschni C1=6.18)")
    axes[0].set_xlabel(r"theta (graus, 0=PMS)")
    axes[0].set_ylabel("h_c (kW/m^2 K, escala log)")
    axes[0].set_title("Coeficiente de troca termica de Woschni\n"
                      f"(F_calib=2.3 calibrado para refrig. agua "
                      f"de rio T_parede={T_PAREDE:.0f} K)",
                      fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.3, which="both")

    # (2) Q_wall acumulado(theta)
    axes[1].plot(theta[mask], Q_wall_acum_vec[mask],
                 color="#0277bd", lw=1.8, label="Q_wall acumulado")
    axes[1].axhline(Q_total, color="gray", ls=":", lw=0.8, alpha=0.7,
                    label=f"Q_combustivel = {Q_total:.0f} J/ciclo")
    pct = res.Q_parede_J / Q_total * 100 if Q_total > 0 else 0
    axes[1].fill_between(theta[mask], 0, Q_wall_acum_vec[mask],
                         color="#0277bd", alpha=0.15)
    axes[1].set_xlabel(r"theta (graus, 0=PMS)")
    axes[1].set_ylabel("Q acumulado (J/ciclo)")
    axes[1].set_title(f"Calor cumulativo perdido pela parede\n"
                      f"Q_parede/Q_combustivel = {pct:.1f}%",
                      fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    fig.suptitle("MWM D229.6 — Perfil de troca termica de Woschni "
                 "(validacao da calibracao)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = Path(base_dir) / "outputs/figuras/fig_troca_termica_motor.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  [troca-termica] OK -> {fig_path.name}")
        print(f"    h_c maximo = {h_c_vec.max() / 1000:.2f} kW/m^2 K  "
              f"(durante combustao)")
        print(f"    Q_wall total = {Q_wall_acum:.0f} J ({pct:.1f}% de Q_combustivel)")
    return {"h_c": h_c_vec, "Q_wall_acum": Q_wall_acum_vec, "theta": theta}


# ---------------------------------------------------------------------------
# 5. P-V MULTI-CARGA (4 ciclos sobrepostos)
# ---------------------------------------------------------------------------
def gerar_pv_multicarga(base_dir: str,
                        verbose: bool = True) -> pd.DataFrame:
    """Roda o motor em 4 cargas e sobrepoe os diagramas P-V.

    Saidas: outputs/figuras/fig_pv_multicarga.png
            (tabela de metricas ja vem do curva_carga)
    """
    if verbose:
        print("  [pv-multi] rodando 4 cargas para diagrama P-V comparativo...")

    motor = ParametrosMotor()
    combustao = ParametrosCombustao()

    # 4 pontos representativos
    pontos = [
        (1.10, "100% carga"),
        (1.60, "~70% carga"),
        (2.50, "~40% carga"),
        (4.00, "~20% carga"),
    ]
    cores = ["#c62828", "#fb8c00", "#1565c0", "#2e7d32"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    rows = []

    for (lam, label), cor in zip(pontos, cores):
        comb = ParametrosCombustivel(lambda_ar=lam)
        try:
            sim = SimuladorMotorDiesel(motor, comb, combustao)
            res = sim.analisar_desempenho_e_emissoes(d_theta=0.5)
            V_cm3 = res.V_ciclo_m3 * 1e6
            P_bar = res.P_ciclo_Pa / 1e5

            label_cheio = (f"{label}: P={res.potencia_kW:.1f} kW, "
                           f"P_max={res.p_max_bar:.1f} bar, "
                           f"eta={res.eficiencia_termica:.1f}%")

            # (a) Linear
            axes[0].plot(V_cm3, P_bar, color=cor, lw=1.6,
                         alpha=0.9, label=label_cheio)
            # (b) Log-log
            axes[1].loglog(V_cm3, P_bar, color=cor, lw=1.6,
                           alpha=0.9, label=label)

            rows.append({"label": label, "lambda_ar": lam,
                         "P_max_bar": res.p_max_bar,
                         "potencia_kW": res.potencia_kW,
                         "BSFC_g_kWh": res.bsfc_g_kWh,
                         "eta_brake_pct": res.eficiencia_termica})
            if verbose:
                print(f"    {label}: P_max={res.p_max_bar:.1f} bar  "
                      f"BSFC={res.bsfc_g_kWh:.1f} g/kWh")
        except Exception as exc:
            if verbose:
                print(f"    {label}: FALHOU ({exc})")

    axes[0].set_xlabel("Volume do cilindro (cm^3)")
    axes[0].set_ylabel("Pressao (bar)")
    axes[0].set_title("Diagrama P-V (linear) — efeito da carga",
                      fontweight="bold")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Volume (cm^3, log)")
    axes[1].set_ylabel("Pressao (bar, log)")
    axes[1].set_title("Diagrama P-V (log-log)\n"
                      "politropicos: inclinacoes ~ gamma",
                      fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.3, which="both")

    fig.suptitle("MWM D229.6 — Diagrama P-V comparativo (4 cargas)\n"
                 "Pico de pressao colapsa em carga parcial = "
                 "trabalho indicado menor = BSFC sobe",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    fig_path = Path(base_dir) / "outputs/figuras/fig_pv_multicarga.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  [pv-multi] OK -> {fig_path.name}")
    return df


# ---------------------------------------------------------------------------
# 6. ROHR MULTI-CARGA (4 ciclos sobrepostos)
# ---------------------------------------------------------------------------
def gerar_rohr_multicarga(base_dir: str,
                           verbose: bool = True) -> pd.DataFrame:
    """Roda o motor em 4 cargas e sobrepoe as curvas de ROHR
    (taxa de liberacao de calor) e xb acumulada.

    Saida: outputs/figuras/fig_rohr_multicarga.png
    """
    if verbose:
        print("  [rohr-multi] rodando 4 cargas para ROHR comparativo...")

    motor = ParametrosMotor()
    combustao = ParametrosCombustao()

    pontos = [
        (1.10, "100% carga"),
        (1.60, "~70% carga"),
        (2.50, "~40% carga"),
        (4.00, "~20% carga"),
    ]
    cores = ["#c62828", "#fb8c00", "#1565c0", "#2e7d32"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    rows = []

    for (lam, label), cor in zip(pontos, cores):
        comb = ParametrosCombustivel(lambda_ar=lam)
        try:
            sim = SimuladorMotorDiesel(motor, comb, combustao)
            res = sim.analisar_desempenho_e_emissoes(d_theta=0.5)
            theta = res.Theta_ciclo_deg

            # ROHR via xb (mesma forma do motor_validacao)
            xb = np.array([fracao_queimada_dupla_wiebe(t, combustao)
                           for t in theta])
            rohr = np.gradient(xb, theta)

            # Escala ROHR pela energia liberada por ciclo (J/deg)
            Q_total = res.Q_total_J
            rohr_J_deg = rohr * Q_total

            mask = (theta >= -30) & (theta <= 80)

            axes[0].plot(theta[mask], rohr_J_deg[mask], color=cor, lw=1.6,
                         alpha=0.9,
                         label=f"{label} (Q_total={Q_total:.0f} J)")
            axes[1].plot(theta[mask], xb[mask], color=cor, lw=1.5,
                         alpha=0.9, label=label)

            rows.append({"label": label, "lambda_ar": lam,
                         "Q_total_J": Q_total,
                         "ROHR_max_J_deg": float(np.max(rohr_J_deg))})
            if verbose:
                print(f"    {label}: Q_total={Q_total:.0f} J  "
                      f"ROHR_max={np.max(rohr_J_deg):.0f} J/deg")
        except Exception as exc:
            if verbose:
                print(f"    {label}: FALHOU ({exc})")

    axes[0].axvline(combustao.theta_inj, color="gray", ls="--",
                    lw=0.7, alpha=0.6,
                    label=f"theta_inj={combustao.theta_inj}")
    axes[0].axvline(0, color="gray", ls=":", lw=0.7, alpha=0.5,
                    label="PMS")
    axes[0].set_xlabel(r"theta (graus, 0=PMS)")
    axes[0].set_ylabel("Taxa de liberacao de calor dQ/dtheta (J/deg)")
    axes[0].set_title("ROHR — efeito da carga sobre liberacao de calor",
                      fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].axhline(1.0, color="gray", ls=":", lw=0.5, alpha=0.5)
    axes[1].axvline(combustao.theta_inj, color="gray", ls="--",
                    lw=0.7, alpha=0.6)
    axes[1].set_xlabel(r"theta (graus, 0=PMS)")
    axes[1].set_ylabel(r"Fracao queimada x_b (-)")
    axes[1].set_title("Combustao acumulada (perfil x_b normalizado)",
                      fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    fig.suptitle("MWM D229.6 — ROHR e fracao queimada comparativo "
                 "(4 cargas)\n"
                 "ROHR escalado por Q_total/ciclo: amplitudes refletem "
                 "diferenca de massa de combustivel injetada",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    fig_path = Path(base_dir) / "outputs/figuras/fig_rohr_multicarga.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  [rohr-multi] OK -> {fig_path.name}")
    return df


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------
def rodar_extensoes_motor(res: AnaliseCompleta, base_dir: str,
                           verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Roda as 3 extensoes em sequencia: curva de carga, decomposicao
    exergetica, sensibilidade. Tempo total: ~3-7 minutos."""
    if verbose:
        print("\n" + "=" * 70)
        print("EXTENSOES DO MOTOR 0D — curva de carga, exergia, sensibilidade")
        print("=" * 70)

    out = {}
    out["curva_carga"] = rodar_curva_carga(base_dir, verbose=verbose)
    out["balanco_exergetico"] = decompor_exergia(res, base_dir, verbose=verbose)
    out["sensibilidade"] = rodar_sensibilidade(base_dir, verbose=verbose)
    # Novas analises de plotagem (prioridade alta)
    out["troca_termica"] = gerar_perfil_troca_termica(res, base_dir,
                                                       verbose=verbose)
    out["pv_multicarga"] = gerar_pv_multicarga(base_dir, verbose=verbose)
    out["rohr_multicarga"] = gerar_rohr_multicarga(base_dir, verbose=verbose)

    if verbose:
        print("=" * 70)
        print("Extensoes do motor concluidas (6 analises).")
        print("=" * 70)
    return out


if __name__ == "__main__":
    from motor_0d import simular_motor_nominal
    base_dir = str(Path(__file__).resolve().parent.parent)
    print("Rodando simulacao nominal de referencia...")
    res = simular_motor_nominal()
    rodar_extensoes_motor(res, base_dir)
