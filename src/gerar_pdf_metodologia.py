"""
gerar_pdf_metodologia.py — Consolida em um unico PDF todas as tabelas,
figuras e resultados gerados pelo codigo, organizados em 3 capitulos
correspondentes as 3 partes da metodologia do TCC:

  Capitulo 1 — Modelagem 0D (motor MWM D229-6)
  Capitulo 2 — Analise Exergoeconomica (SPECO)
  Capitulo 3 — Otimizacao / Programacao Linear
              (+ secao de pos-analises de sensibilidade e validacao)

Cada figura e tabela vem com legenda explicativa detalhada (o que mostra,
como ler, o que se conclui).

O PDF final e salvo em outputs/metodologia_completa.pdf.

Uso:
    python src/gerar_pdf_metodologia.py
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


# --------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figuras"
TAB = OUT / "tabelas"
GRID = OUT / "grid"
GRIDR = OUT / "grid_refinado"
CVAL = OUT / "cross_validate"
MC = OUT / "monte_carlo"
MCEXT = OUT / "monte_carlo_estendido"
MCREOT = OUT / "monte_carlo_reotim"
SOBOL = OUT / "sobol"

PDF_PATH = OUT / "metodologia_completa.pdf"


# --------------------------------------------------------------------- #
# Helpers de paginacao
# --------------------------------------------------------------------- #
PAG_W, PAG_H = 8.27, 11.69  # A4 retrato em polegadas


def _new_page():
    fig = plt.figure(figsize=(PAG_W, PAG_H))
    return fig


def _save(pdf: PdfPages, fig) -> None:
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def pagina_capa(pdf: PdfPages) -> None:
    """Capa do documento."""
    fig = _new_page()
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    ax.text(
        0.5, 0.78,
        "Relatorio Consolidado de Resultados",
        ha="center", va="center", fontsize=22, weight="bold",
    )
    ax.text(
        0.5, 0.72,
        "Sistema Hibrido Diesel + FV + Eolica + Bateria + Hidrocinetica\n"
        "para Instalacao Flutuante no Rio Negro, Manaus",
        ha="center", va="center", fontsize=14,
    )
    ax.text(
        0.5, 0.58,
        "Organizado por parte da metodologia:",
        ha="center", va="center", fontsize=12, style="italic",
    )
    ax.text(
        0.5, 0.50,
        "1) Modelagem 0D do motor diesel\n"
        "2) Analise exergoeconomica (SPECO)\n"
        "3) Otimizacao / Programacao Linear\n"
        "    (+ pos-analises de sensibilidade)",
        ha="center", va="center", fontsize=12,
    )
    ax.text(
        0.5, 0.34,
        "Cada figura e tabela vem com legenda explicativa\n"
        "(o que mostra, como ler, o que se conclui).",
        ha="center", va="center", fontsize=10, style="italic",
        color="#555555",
    )
    ax.text(
        0.5, 0.18,
        "TCC — Engenharia Mecanica\nGabriel Queiroz",
        ha="center", va="center", fontsize=11,
    )
    ax.text(
        0.5, 0.08,
        "Arquivo gerado automaticamente a partir de outputs/",
        ha="center", va="center", fontsize=9, color="#555555",
    )
    _save(pdf, fig)


def pagina_secao(
    pdf: PdfPages,
    numero: str,
    titulo: str,
    descricao: str,
    bullets: Optional[Sequence[str]] = None,
) -> None:
    """Separador de capitulo."""
    fig = _new_page()
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(
        0.08, 0.86, f"Parte {numero}",
        fontsize=14, color="#666666", weight="bold",
    )
    ax.text(
        0.08, 0.78, titulo,
        fontsize=22, weight="bold",
    )
    # linha decorativa
    ax.plot([0.08, 0.92], [0.745, 0.745], color="#444444", lw=1.2)
    # quebra a descricao em paragrafos manuais
    desc_wrapped = "\n".join(textwrap.wrap(descricao, width=95))
    ax.text(
        0.08, 0.70, desc_wrapped,
        fontsize=11, va="top",
    )
    if bullets:
        # comeca os bullets logo abaixo da descricao
        n_lin_desc = desc_wrapped.count("\n") + 1
        y = 0.70 - 0.025 * n_lin_desc - 0.04
        for item in bullets:
            wrapped = textwrap.wrap(item, width=98)
            for j, linha in enumerate(wrapped):
                prefix = "•  " if j == 0 else "    "
                ax.text(0.10, y, prefix + linha, fontsize=10.5, va="top")
                y -= 0.028
            y -= 0.005
    _save(pdf, fig)


def _wrap_legenda(legenda: str, largura: int = 110) -> str:
    """Quebra a legenda em linhas de 'largura' caracteres."""
    paragrafos = legenda.split("\n")
    out_lines = []
    for p in paragrafos:
        if not p.strip():
            out_lines.append("")
            continue
        out_lines.extend(textwrap.wrap(p, width=largura) or [""])
    return "\n".join(out_lines)


def pagina_imagem(
    pdf: PdfPages,
    caminho: Path,
    titulo: str,
    legenda: Optional[str] = None,
) -> None:
    """Pagina com uma imagem + titulo + legenda explicativa.

    Layout dinamico: se a legenda for longa, o espaco da imagem encolhe
    para acomoda-la sem cortar o texto.
    """
    if not caminho.exists():
        return
    fig = _new_page()
    fig.patch.set_facecolor("white")

    # Titulo
    ax_t = fig.add_axes([0.07, 0.94, 0.86, 0.04])
    ax_t.axis("off")
    ax_t.text(0.0, 0.5, titulo, fontsize=12.5, weight="bold", va="center")

    # Calcula altura necessaria para a legenda
    if legenda:
        legenda_wrapped = _wrap_legenda(legenda, largura=110)
        n_linhas_legenda = legenda_wrapped.count("\n") + 1
        # ~0.018 da pagina por linha de fonte 8.5
        h_legenda = max(0.10, min(0.40, 0.022 * n_linhas_legenda + 0.02))
    else:
        legenda_wrapped = None
        h_legenda = 0.0

    # Area da imagem
    y_img_bottom = 0.04 + h_legenda + 0.02
    h_img = 0.92 - y_img_bottom
    ax = fig.add_axes([0.07, y_img_bottom, 0.86, h_img])
    ax.axis("off")
    try:
        img = mpimg.imread(str(caminho))
        ax.imshow(img)
    except Exception as e:
        ax.text(0.5, 0.5, f"[Falha ao carregar {caminho.name}: {e}]",
                ha="center", va="center", fontsize=10)

    # Legenda
    if legenda_wrapped:
        ax_l = fig.add_axes([0.07, 0.04, 0.86, h_legenda])
        ax_l.axis("off")
        ax_l.text(0.0, 1.0, legenda_wrapped, fontsize=8.5,
                  color="#222222", va="top", linespacing=1.35)
    _save(pdf, fig)


def _fmt_cell(v) -> str:
    if isinstance(v, float):
        if np.isnan(v):
            return ""
        if v == 0:
            return "0"
        if abs(v) >= 1000:
            return f"{v:,.0f}".replace(",", " ")
        if abs(v) >= 10:
            return f"{v:.2f}"
        if abs(v) >= 1:
            return f"{v:.3f}"
        if abs(v) >= 0.01:
            return f"{v:.4f}"
        return f"{v:.2e}"
    return str(v)


def pagina_tabela(
    pdf: PdfPages,
    df: pd.DataFrame,
    titulo: str,
    legenda: Optional[str] = None,
    max_rows_per_page: int = 26,
    colunas: Optional[Sequence[str]] = None,
    retrato: bool = True,
) -> None:
    """Renderiza um DataFrame como tabela, quebrando em varias paginas se
    necessario. A legenda explicativa aparece na ultima pagina."""
    if colunas is not None:
        df = df[list(colunas)]
    df_fmt = df.copy()
    for c in df_fmt.columns:
        df_fmt[c] = df_fmt[c].apply(_fmt_cell)

    n = len(df_fmt)
    n_paginas = max(1, (n + max_rows_per_page - 1) // max_rows_per_page)
    for p in range(n_paginas):
        i0 = p * max_rows_per_page
        i1 = min(i0 + max_rows_per_page, n)
        bloco = df_fmt.iloc[i0:i1]

        if retrato:
            fig = plt.figure(figsize=(PAG_W, PAG_H))
        else:
            fig = plt.figure(figsize=(PAG_H, PAG_W))
        fig.patch.set_facecolor("white")
        ax_t = fig.add_axes([0.05, 0.94, 0.90, 0.04])
        ax_t.axis("off")
        suf = f"  (parte {p+1}/{n_paginas})" if n_paginas > 1 else ""
        ax_t.text(0.0, 0.5, titulo + suf, fontsize=12.5,
                  weight="bold", va="center")

        # Calcula altura da legenda (so na ultima pagina)
        if legenda and p == n_paginas - 1:
            legenda_wrapped = _wrap_legenda(legenda, largura=130)
            n_lin = legenda_wrapped.count("\n") + 1
            h_leg = max(0.08, min(0.35, 0.020 * n_lin + 0.02))
        else:
            legenda_wrapped = None
            h_leg = 0.0

        y_tab_bottom = 0.04 + h_leg + 0.01
        h_tab = 0.92 - y_tab_bottom
        ax = fig.add_axes([0.03, y_tab_bottom, 0.94, h_tab])
        ax.axis("off")
        tabela = ax.table(
            cellText=bloco.values,
            colLabels=list(bloco.columns),
            loc="upper center",
            cellLoc="center",
        )
        tabela.auto_set_font_size(False)
        fontsize = 7 if len(bloco.columns) > 8 else 8
        tabela.set_fontsize(fontsize)
        tabela.scale(1.0, 1.25)
        # Cabecalho em negrito
        for (r, c), cell in tabela.get_celld().items():
            if r == 0:
                cell.set_text_props(weight="bold", color="white")
                cell.set_facecolor("#495057")
            else:
                cell.set_facecolor("#f8f9fa" if r % 2 else "white")
            cell.set_edgecolor("#adb5bd")

        if legenda_wrapped:
            ax_l = fig.add_axes([0.05, 0.04, 0.9, h_leg])
            ax_l.axis("off")
            ax_l.text(0.0, 1.0, legenda_wrapped, fontsize=8.5,
                      color="#222222", va="top", linespacing=1.35)
        _save(pdf, fig)


# --------------------------------------------------------------------- #
# Capitulo 1 — Modelagem 0D
# --------------------------------------------------------------------- #
def capitulo_0d(pdf: PdfPages) -> None:
    pagina_secao(
        pdf, "1", "Modelagem 0D — MWM D229-6",
        descricao=(
            "Simulador zero-dimensional de ciclo fechado do motor diesel "
            "MWM D229-6 (6 cil., 102x120 mm, RC 17:1, 2000 RPM). Resolve a "
            "1a Lei da Termodinamica passo a passo (d_theta=0,5 graus) com "
            "propriedades reais de gas via Cantera, modelo de combustao por "
            "dupla funcao Wiebe (pre-mistura + difusao), troca termica de "
            "Woschni (cilindro refrigerado por agua de rio) e formacao de "
            "NOx pelo mecanismo de Zeldovich. As saidas alimentam direta-"
            "mente a analise exergoeconomica do Capitulo 2 (BSFC, CO2, "
            "Ex_destruida, eta_ex, custo_exergia_motor).\n\n"
            "VALORES NOMINAIS DA SIMULACAO 0D (rodada atual): BSFC = 232,5 "
            "g/kWh (carga 84,8%, lambda=1,30), CO2 = 732,4 g/kWh, eta_brake "
            "= 36,4%, P_max = 84,7 bar, T_max = 2026 K, NOx = 42 ppm. O "
            "mapa BSFC vs carga (Cap. 1, Fig. 1.5) entra como dado de "
            "entrada nos modelos de otimizacao dos Capitulos 3-4 (curva U "
            "real, 233-338 g/kWh, substitui a curva U fenomenologica do "
            "fallback). O flag --skip-motor do orquestrador usa BSFC=218,4 "
            "g/kWh (default historico, ~6 % otimista vs 232,5 atual); "
            "estes resultados ja refletem o BSFC real do 0D."
        ),
        bullets=[
            "Equacao de energia 1a Lei em cilindro fechado (IVC -> EVO)",
            "Cantera + nDodecane_Reitz.yaml para propriedades reais de gas",
            "Dupla Wiebe: beta1=0,30 (pre-mistura), beta2=0,70 (difusao), "
            "duracoes 20/45 graus, atraso de ignicao ajustado para "
            "T_admissao=308 K (atmosfera amazonica)",
            "Woschni com C1=2,28 (compressao), C1=6,18 (combustao), F_calib=2,3 "
            "para refrigeracao por agua de rio (T_parede=440 K)",
            "Zeldovich estendido (kinetic-only) integrado ao longo do ciclo",
            "Saidas validadas: P_max em 70-90 bar, T_max em 1800-2200 K, "
            "eta_i em 38-44 %, ISFC em 200-260 g/kWh",
        ],
    )

    # --- Figura 1.1: Diagrama P-V ---
    pagina_imagem(
        pdf, FIG / "fig_diagrama_pv.png",
        "Figura 1.1 — Diagrama P-V do ciclo (linear e log-log)",
        legenda=(
            "O QUE MOSTRA: pressao no cilindro (eixo y, bar) em funcao do "
            "volume instantaneo (eixo x, cm^3) ao longo de um ciclo "
            "completo. A area fechada pela curva e o trabalho indicado por "
            "ciclo, W_i = integral de P dV.\n"
            "COMO LER: o trecho ascendente a direita representa a "
            "compressao adiabatica do ar; o pico (canto superior esquerdo) "
            "corresponde a combustao com pequeno aumento de volume; em "
            "seguida vem a expansao (descida) que entrega trabalho ao "
            "pistao; e por fim o escape e a admissao na linha inferior. O "
            "grafico log-log a direita transforma os trechos politropicos "
            "em retas, confirmando que P*V^n = constante com n proximo de "
            "1,35 (compressao) e 1,25 (expansao).\n"
            "CONCLUSAO: a forma 'gota' centrada confirma combustao iniciada "
            "perto do PMS, sem pre-ignicao (sem laco no canto superior "
            "direito) e sem combustao tardia (sem 'ressaltos' na expansao). "
            "P_max dentro da faixa do dossie do MWM (70-90 bar) valida a "
            "calibracao da Wiebe e da Woschni."
        ),
    )

    # --- Figura 1.2: P e T vs theta ---
    pagina_imagem(
        pdf, FIG / "fig_diagrama_p_theta.png",
        "Figura 1.2 — Pressao e temperatura vs angulo do virabrequim",
        legenda=(
            "O QUE MOSTRA: evolucao da pressao (curva azul, eixo esquerdo) "
            "e da temperatura (curva vermelha tracejada, eixo direito) em "
            "funcao do angulo do virabrequim theta (graus, com 0 = PMS).\n"
            "COMO LER: as linhas verticais marcam (i) -23 graus = timing de "
            "injecao do bico (pelo manual do MWM), (ii) -8 graus = inicio "
            "efetivo da combustao apos o atraso de ignicao (~15 graus, "
            "alongado pela admissao quente e umida amazonica), (iii) 0 "
            "graus = PMS, (iv) theta_Pmax = angulo do pico de pressao. O "
            "pico de P ocorre poucos graus apos o PMS (combustao em ciclo "
            "Diesel direto), e o pico de T ocorre logo depois do pico de P "
            "(ainda esta queimando combustivel na fase difusiva).\n"
            "CONCLUSAO: T_max entre 1800 e 2200 K e a janela onde a "
            "formacao de NOx via Zeldovich ('NOx termico') e mais "
            "intensa — diretamente relacionada com as emissoes calculadas "
            "no Capitulo 2."
        ),
    )

    # --- Figura 1.3: ROHR ---
    pagina_imagem(
        pdf, FIG / "fig_rohr_comparativo.png",
        "Figura 1.3 — Taxa de liberacao de calor (ROHR): Wiebe 1 + Wiebe 2 + Total",
        legenda=(
            "O QUE MOSTRA: a esquerda, dx_b/d_theta (taxa instantanea de "
            "queima); a direita, x_b acumulada (fracao queimada).\n"
            "COMO LER: a curva preta e a taxa total. A vermelha tracejada "
            "(Wiebe 1) representa a fase pre-misturada — combustao rapida "
            "do combustivel injetado durante o atraso de ignicao; "
            "concentra ~30 % do calor liberado em ~20 graus. A azul "
            "tracejada (Wiebe 2) representa a fase difusiva — combustao "
            "controlada pela mistura turbulenta entre jato de combustivel "
            "e ar; libera ~70 % do calor em ~45 graus. A direita, x_b sai "
            "de 0 e tende a 1 (queima completa).\n"
            "CONCLUSAO: o padrao dual (pico estreito e curto seguido de "
            "platafornma larga) e a assinatura termodinamica do ciclo "
            "Diesel direto. A separacao bem marcada entre as duas fases "
            "confirma que a calibracao representa fisicamente um motor "
            "aspirado de injecao direta, sem common-rail piloto."
        ),
    )

    # --- Tabela 1.1: validacao ---
    arq = TAB / "motor_0d_validacao.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 1.1 — Validacao e indicadores do motor 0D",
            legenda=(
                "O QUE MOSTRA: 4 criterios de validacao contra o dossie do "
                "MWM D229.6 (P_max, T_max, eta_i, ISFC) seguidos de "
                "indicadores informativos (BSFC, potencia, torque, MEPs, "
                "Q_parede, NOx, CO2) e dos 4 indicadores exergeticos do "
                "motor que alimentam o Capitulo 2.\n"
                "COMO LER: status 'OK' significa que o valor caiu dentro da "
                "faixa do fabricante; 'FORA' indicaria erro de calibracao "
                "da Wiebe ou Woschni. Os 4 criterios de aceite sao: P_max "
                "70-90 bar, T_max 1800-2200 K, eta_i 38-44 %, ISFC 200-260 "
                "g/kWh. Indicadores exergeticos: Ex_destruida (kW perdidos "
                "por irreversibilidades), eta_ex_ciclo (% da exergia do "
                "combustivel convertida em trabalho), Ex_quimica (kJ por "
                "ciclo), custo_exergia_motor (R$ por kWh exergetico "
                "produzido pelo motor).\n"
                "CONCLUSAO: se todos os 4 criterios estao OK, a calibracao "
                "e aceita e o BSFC=218,4 g/kWh e usado como entrada do "
                "Capitulo 2 (consumo especifico do diesel no despacho)."
            ),
        )

    # --- Figura 1.4: curva de carga (BSFC em U) ---
    pagina_imagem(
        pdf, FIG / "fig_curva_carga_motor.png",
        "Figura 1.4 — Curva de carga: BSFC, eta, NOx e P_max vs % carga",
        legenda=(
            "O QUE MOSTRA: 4 paineis com a variacao de BSFC, eficiencia "
            "termica (indicada e no eixo), NOx e pressao maxima do ciclo "
            "em funcao do percentual de carga. A varredura e feita "
            "alterando o lambda_ar (excesso de ar) entre 1,1 (full load) "
            "e 4,0 (carga leve).\n"
            "COMO LER: o painel superior esquerdo mostra a celebre 'curva "
            "em U' do BSFC — minimo em 70-80 % de carga, sobe nos extremos. "
            "Em carga baixa, o motor 'atravessa' combustivel para vencer "
            "as perdas internas (atrito, troca termica). Em full load, "
            "a riqueza alta degrada a combustao (smoke limit). NOx em "
            "escala log evidencia a forte dependencia do pico de "
            "temperatura: cargas altas tem T_max alto e NOx exponencial.\n"
            "CONCLUSAO: ESTA E A JUSTIFICATIVA FISICA DA BATERIA NO "
            "SISTEMA HIBRIDO. A bateria nivela a carga e mantem o motor "
            "operando proximo ao BSFC minimo (70-80 % de carga), evitando "
            "regiao de baixa eficiencia (BSFC sobe ate ~50 % no idle). "
            "Sem essa curva, a logica do nivelamento via bateria nao "
            "tem fundamento termodinamico."
        ),
    )

    # --- Figura 1.5: decomposicao da exergia ---
    pagina_imagem(
        pdf, FIG / "fig_decomposicao_exergia_motor.png",
        "Figura 1.5 — Decomposicao da exergia do combustivel em 5 destinos",
        legenda=(
            "O QUE MOSTRA: a esquerda, pizza com a divisao da exergia do "
            "combustivel em 5 destinos: (1) eixo (trabalho util), (2) "
            "escape (perda recuperavel via WHR), (3) parede (perda termica "
            "irrecuperavel), (4) atrito mecanico, (5) destruicao na "
            "combustao (irreversibilidade quimica). A direita, a mesma "
            "divisao em forma de cascata horizontal.\n"
            "COMO LER: somar 100 % entre todos os destinos. O eixo (verde) "
            "tipicamente fica em 35-40 % — e a eficiencia exergetica do "
            "motor isolado (η_ex_motor). A maior 'fatia' geralmente e a "
            "destruicao na combustao (~30-35 %), inerente ao processo "
            "Diesel (gradiente termico alto entre chama e ar). Escape (~15 "
            "%) e Q_parede (~10 %) sao perdas para o ambiente.\n"
            "CONCLUSAO: indica ONDE focar para ganhar eficiencia. "
            "Reduzir destruicao na combustao requer mudar o ciclo "
            "(common-rail, multi-injecao); reduzir Q_escape sugere "
            "recuperacao de calor (turbina ORC, regeneracao); reduzir "
            "atrito requer projeto mecanico. Esses indicadores alimentam "
            "diretamente as Tabelas 2.3 (exergoeconomia por fonte)."
        ),
    )

    # --- Figura 1.6: sensibilidade dos parametros ---
    pagina_imagem(
        pdf, FIG / "fig_sensibilidade_motor.png",
        "Figura 1.6 — Sensibilidade dos parametros calibrados (+/- 20 %)",
        legenda=(
            "O QUE MOSTRA: tornado plot do impacto de +/- 20 % em 4 "
            "parametros calibrados (duracao_comb1 e duracao_comb2 da "
            "Wiebe, beta1 = fracao pre-misturada, theta_inj = inicio da "
            "combustao) sobre 3 indicadores (BSFC, P_max, eta_brake).\n"
            "COMO LER: barras claras = perturbacao de -20 %, barras "
            "escuras = +20 %. Eixo x e a variacao percentual do "
            "indicador em relacao ao baseline calibrado. Barras curtas "
            "= parametro pouco sensivel (calibracao robusta); barras "
            "longas = parametro critico (precisa medicao cuidadosa).\n"
            "CONCLUSAO: se as barras de BSFC ficam em |delta| < 5 %, "
            "a calibracao e considerada robusta — o BSFC=218,4 g/kWh "
            "usado no Capitulo 2 nao depende criticamente das "
            "hipoteses do modelo. theta_inj tipicamente e o parametro "
            "de maior alavancagem (timing tem efeito direto sobre "
            "eficiencia)."
        ),
    )

    # --- Tabelas auxiliares das extensoes ---
    arq = TAB / "motor_curva_carga.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 1.2 — Curva de carga: dados detalhados",
            legenda=(
                "O QUE MOSTRA: dados numericos exatos da Figura 1.4. "
                "Para cada lambda_ar varrido: potencia entregue, torque, "
                "BSFC, eficiencias (indicada, brake, mecanica), NOx, "
                "P_max, T_max, IMEP, BMEP e perda termica.\n"
                "COMO LER: linha por linha, do menor lambda (full load) "
                "ao maior (carga leve). A coluna 'carga_pct' normaliza "
                "para o ponto de maior potencia.\n"
                "CONCLUSAO: subsidia analises quantitativas — por exemplo, "
                "se o ponto otimo e 75 % da carga e o motor deve atender "
                "uma demanda de 50 kW, qual capacidade nominal escolher."
            ),
            retrato=False,
        )

    arq = TAB / "motor_balanco_exergetico.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 1.3 — Balanco exergetico decomposto",
            legenda=(
                "O QUE MOSTRA: dados numericos da Figura 1.5. Cada "
                "componente da exergia em kW e como percentual da "
                "exergia do combustivel (Ex_combustivel = 100 %).\n"
                "COMO LER: a soma dos 5 destinos (eixo + escape + "
                "Q_parede + atrito + dest_combustao) deve ser ~100 %. "
                "Pequena diferenca = imprecisao numerica da integracao.\n"
                "CONCLUSAO: numeros para citar diretamente no relatorio "
                "do TCC."
            ),
        )

    # === Figura 1.7: Perfil de troca termica (Woschni) ===
    pagina_imagem(
        pdf, FIG / "fig_troca_termica_motor.png",
        "Figura 1.7 — Perfil de troca termica de Woschni (h_c e Q_wall acumulado)",
        legenda=(
            "O QUE MOSTRA: a esquerda, coeficiente convectivo de "
            "Woschni h_c em funcao do angulo do virabrequim (escala "
            "log). A direita, calor cumulativo perdido pela parede do "
            "cilindro Q_wall(theta). Faixa amarela = janela de "
            "combustao ativa (Woschni usa C1=6.18 nesse trecho; "
            "C1=2.28 fora).\n"
            "COMO LER: h_c salta uma a duas ordens de grandeza durante "
            "a combustao por causa do (a) jato de combustivel "
            "intensificando o swirl turbulento e (b) constante C1 "
            "maior na fase de queima. Em compressao/expansao puras o "
            "h_c fica em ~0,5-2 kW/m^2 K; durante a combustao chega "
            "a 5-15 kW/m^2 K. O Q_wall acumulado cresce mais rapido "
            "neste mesmo intervalo (alta dT entre gas e parede + alto "
            "h_c = alto fluxo termico).\n"
            "CONCLUSAO: valida a calibracao da Woschni (F_calib=2.3) "
            "para refrigeracao por agua de rio (T_parede=440 K). A "
            "fracao Q_parede/Q_combustivel = 6-8 % esta dentro da "
            "faixa tipica para motores diesel diretos sem isolamento "
            "ceramico (Heywood, 1988). Esta figura responde a pergunta "
            "da banca: 'como voce sabe que a Woschni esta correta?'"
        ),
    )

    # === Figura 1.8: P-V multi-carga ===
    pagina_imagem(
        pdf, FIG / "fig_pv_multicarga.png",
        "Figura 1.8 — Diagrama P-V comparativo para 4 cargas (linear + log-log)",
        legenda=(
            "O QUE MOSTRA: 4 ciclos P-V sobrepostos para diferentes "
            "valores de lambda_ar (carga nominal 100% com lambda=1,1 "
            "ate ~20% de carga com lambda=4,0). A esquerda em escala "
            "linear; a direita em log-log para evidenciar os trechos "
            "politropicos.\n"
            "COMO LER: o pico de pressao (canto superior esquerdo) "
            "diminui drasticamente em carga parcial — porque menos "
            "combustivel injetado libera menos calor, menos pressao "
            "na expansao. A area fechada pela curva (= trabalho "
            "indicado) tambem encolhe. O motor perde a eficiencia "
            "porque as perdas internas (atrito, troca termica, "
            "bombeamento) ficam proporcionalmente maiores.\n"
            "CONCLUSAO: PROVA VISUAL da curva em U do BSFC (Fig 1.4). "
            "Mostra POR QUE carga baixa e ineficiente — nao e o "
            "combustivel que muda, e a relacao trabalho_util / "
            "perdas que se deteriora. Justifica diretamente a logica "
            "da bateria: nivelar a carga e manter o motor proximo "
            "do ponto otimo."
        ),
    )

    # === Figura 1.9: ROHR multi-carga ===
    pagina_imagem(
        pdf, FIG / "fig_rohr_multicarga.png",
        "Figura 1.9 — ROHR e fracao queimada comparativo para 4 cargas",
        legenda=(
            "O QUE MOSTRA: a esquerda, taxa de liberacao de calor "
            "(dQ/d_theta em J/deg) escalada pela energia total "
            "liberada por ciclo, para 4 cargas. A direita, fracao "
            "queimada x_b normalizada (0 a 1).\n"
            "COMO LER: a SHAPE do ROHR (perfil temporal: pre-mistura "
            "+ difusiva) e similar entre cargas, mas a AMPLITUDE "
            "varia proporcionalmente a massa de combustivel injetada "
            "(menor em carga parcial). A fase pre-misturada (pico "
            "estreito) e relativamente maior em carga baixa porque o "
            "atraso de ignicao e o mesmo (depende da temperatura, "
            "nao da quantidade de combustivel) — entao mais "
            "combustivel se acumula antes da ignicao.\n"
            "CONCLUSAO: a calibracao Wiebe (beta1=0,30, beta2=0,70) "
            "preserva a estrutura dual da combustao em todas as "
            "cargas. A fracao queimada x_b sempre tende a 1 — "
            "combustao completa em todas as condicoes (sem misfire), "
            "consistente com motor diesel direto bem dimensionado."
        ),
    )

    arq = TAB / "motor_sensibilidade.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 1.4 — Sensibilidade: dados detalhados",
            legenda=(
                "O QUE MOSTRA: dados numericos da Figura 1.6. Linha "
                "'baseline' e a calibracao oficial; demais linhas sao "
                "as perturbacoes (+/- 20 %) com as variacoes resultantes "
                "em BSFC, P_max, T_max e eta_brake.\n"
                "COMO LER: |delta_BSFC_pct| pequeno (< 5 %) significa "
                "que o BSFC nao e sensivel aquela perturbacao. Maior "
                "valor identifica o parametro mais critico.\n"
                "CONCLUSAO: se nenhum |delta_BSFC_pct| ultrapassa 10 %, "
                "a calibracao e considerada robusta para o uso na "
                "exergoeconomia do Capitulo 2."
            ),
            retrato=False,
        )


# --------------------------------------------------------------------- #
# Capitulo 2 — Exergoeconomia (SPECO)
# --------------------------------------------------------------------- #
def capitulo_exergo(pdf: PdfPages) -> None:
    pagina_secao(
        pdf, "2", "Analise Exergoeconomica (SPECO)",
        descricao=(
            "Aplicacao do metodo SPECO (Specific Exergy Costing) a 30 "
            "configuracoes candidatas (C1 a C30) em 3 cenarios de demanda "
            "tipicos do Rio Negro: A (posto + mercadinho flutuante, 12 000 "
            "kWh/a), B (moradia ribeirinha, 2 400 kWh/a) e C (restaurante "
            "flutuante, 9 000 kWh/a). As 30 configuracoes cobrem (2^5-1) - 1 "
            "combinacoes booleanas das 5 fontes (FV, eolica, bateria, "
            "diesel, hidrocinetica): C1-C14 sao familias historicas sem "
            "hidrocinetica; C16-C31 sao as mesmas combinacoes incluindo a "
            "hidrocinetica fluvial (Smart Free Stream). C15 e a CONFIG "
            "OTIMA (marcador da solucao dimensionada pelo LP/MILP); "
            "sua topologia booleana coincide com C23 (DIESEL+HID+FV+EOL"
            "+BAT), mas as CAPACIDADES de C15 sao otimizadas (x_FV*, "
            "x_BAT*, etc.) enquanto C23 usa capacidades nominais do "
            "sistema padrao - por isso C15 conta como uma 31a linha no "
            "catalogo apesar da redundancia topologica. A funcao "
            "`identificar_equivalente()` EXCLUI C15 ao mapear a solucao "
            "otima em uma das outras 30 topologias nomeadas (C20, C6, "
            "C21 etc.). Os fluxos de custo por fonte sao anualizados via "
            "Fator de Recuperacao de Capital e convertidos em custo "
            "especifico de exergia (c_ex em R$/kWh_ex). O modelo Rio Negro "
            "adiciona +15 % de logistica no CAPEX, +0,40 R$/Wp para "
            "estrutura flutuante, diesel a 11 R$/L (frete fluvial) e "
            "bonus de PR_FV = 1,07 (resfriamento natural sobre agua)."
        ),
        bullets=[
            "CAPEX (modo Rio Negro): FV efetivo ~5,00 R$/Wp; BAT 1500 "
            "R$/kWh; DSL 2500 R$/kW; HID 25 000 R$/kW (turbina + ancoragem "
            "+ logistica); eolica desativada (vento medio Manaus < 3 m/s)",
            "Taxa de desconto real 7,4 %; vida util por equipamento "
            "(FV 25 a, BAT 12 a, DSL 15 a, HID 20 a)",
            "Combustivel: diesel S10 a 11,00 R$/L, PCI 10,03 kWh/L, "
            "phi=1,065",
            "Custo ambiental: 200 R$/ton de CO2 (preco de carbono "
            "indicativo)",
            "Despacho hora a hora (8760 h/ano) com TMY sintetico de "
            "Manaus e perfil de velocidade do Rio Negro (CF_HID ~ 43 %)",
            "Indicadores: c_ex global, eta_ex, CO2_ton/ano, VPL_15a, "
            "fator exergoeconomico f_k, taxa de destruicao de exergia y_D",
        ],
    )

    # ===== Figuras comparativas entre configuracoes =====
    comparativos = [
        ("comparativo_cex.png",
         "Figura 2.1 — Custo exergetico global c_ex por configuracao",
         "O QUE MOSTRA: c_ex (R$/kWh_ex) de cada configuracao C1-C30 nos "
         "3 cenarios (A, B, C). c_ex e quanto custa, em moeda, gerar 1 kWh "
         "de exergia util.\n"
         "COMO LER: barras menores = configuracoes mais eficientes "
         "economicamente. C1 (so diesel) tipicamente fica em 1,0-1,5 "
         "R$/kWh por causa do combustivel caro do Rio Negro. As "
         "configuracoes sem diesel C17-C30 (Grupos 3-6 do catalogo) "
         "caem para 0,7-1,1 R$/kWh - mas apresentam confiabilidade "
         "baixa por nao terem backup garantido contra incerteza "
         "(violam R8b da filosofia v5).\n"
         "CONCLUSAO: a inclusao progressiva de FV e bateria reduz o c_ex "
         "em 30-50 %. A solucao OTIMA do MILP (sentinela OTIMO) mapeia "
         "para uma config do Grupo 2 (com diesel obrigatorio): C6 "
         "(DIESEL+FV+BAT) ou C13 (DIESEL+FV+BAT+HID) - confirmacao "
         "independente do resultado da otimizacao LP do Capitulo 3 e "
         "do MILP integrado v5 do Capitulo 4."),
        ("comparativo_LCOE.png",
         "Figura 2.2 — LCOE (R$/kWh) por configuracao",
         "O QUE MOSTRA: Levelized Cost of Energy — preco medio de venda "
         "necessario para zerar o VPL ao longo de 15 anos. Inclui CAPEX "
         "anualizado + O&M + combustivel + custo ambiental.\n"
         "COMO LER: e o indicador mais usado em projetos de geracao "
         "(NREL, IEA). Quanto menor, mais competitiva a tecnologia. "
         "Tipicamente 0,80-1,40 R$/kWh para sistemas off-grid amazonicos "
         "(versus 0,80 R$/kWh tarifa Eletrobras Amazonas em 2026).\n"
         "DIFERENCA PARA c_ex: LCOE usa energia eletrica (kWh); c_ex usa "
         "exergia (qualidade termodinamica). Para sistemas eletricos, "
         "LCOE ~ c_ex porque energia ~ exergia (Carnot ~ 100 %)."),
        ("comparativo_VPL.png",
         "Figura 2.3 — VPL em 15 anos por configuracao",
         "O QUE MOSTRA: Valor Presente Liquido em 15 anos, isto e, a "
         "economia acumulada de cada configuracao em relacao ao baseline "
         "diesel puro (C1), trazida a valor presente com taxa real de "
         "7,4 % a.a.\n"
         "COMO LER: VPL > 0 significa que a configuracao e financeiramente "
         "viavel (paga o investimento). VPL < 0 = prejuizo. Configuracoes "
         "com bateria e diesel tem VPL maior porque substituem litros de "
         "diesel ao longo de 15 anos.\n"
         "ATENCAO 1: VPL nominal nao penaliza falta de atendimento. "
         "Configuracoes como C28 (eolica pura) e C25 (BAT+EOL) "
         "apresentam VPL alto mas confiabilidade < 5 % - sao classificadas "
         "como Inviavel pela coluna status_financeiro (criterio: "
         "confiabilidade >= 99 %). Use o status como PRIMEIRO FILTRO.\n"
         "ATENCAO 2: a filosofia oficial do TCC (v5, Cap. 4) IMPOE motor "
         "diesel obrigatorio (>=12,5 % da demanda, R8b). As 14 configs "
         "sem diesel do catalogo (C17-C30: Grupos 3, 4, 5 e 6) violam "
         "essa premissa e aparecem com 'compativel_v5 = False' no "
         "resumo_global. As 16 configs com diesel (C1-C16, Grupos 1 e 2) "
         "+ a sentinela OTIMO (solucao do LP/MILP) sao as candidatas "
         "reais para a defesa.\n"
         "JUSTIFICATIVA das configs sem diesel ficarem no catalogo mas "
         "NAO serem escolhidas - o flutuante isolado do Rio Negro opera "
         "sob INCERTEZA ESTRUTURAL que o diesel cobre: (i) dias nublados "
         "consecutivos na estacao chuvosa (FV gera <30% nominal por 3-7 "
         "dias); (ii) seca extrema (out-nov) reduz vazao do rio e "
         "potencia hidrocinetica; (iii) vento Manaus < 3 m/s na media "
         "(eolica nula > 70% do ano); (iv) falhas operacionais; "
         "(v) picos de demanda extraordinarios. As configs sem diesel "
         "sao mantidas como CONTROLE TEORICO (mostram a fronteira sem "
         "R8b: o que aconteceria se confiabilidade pudesse ser "
         "ignorada). O diesel garante atendimento mesmo nesses cenarios "
         "criticos; a R8b calibra essa margem em 12,5% da demanda anual.\n"
         "CONCLUSAO: o ranking de VPL define a ordem de preferencia "
         "financeira. Ele tipicamente coincide com o ranking inverso do "
         "c_ex. Os otimos do MILP sazonal SEM R9 (fronteira teorica): "
         "VPL C15 em Cen A = R$ 666,7k (equivalente C29 HID+FV+BAT); "
         "Cen B = R$ 348,7k (equivalente C10 FV+BAT); Cen C = "
         "R$ 585,0k (equivalente C29). Com R9 (alpha=12,5%) e v5 "
         "(Cap. 4) os VPLs caem para R$ 396k/247k/392k e os "
         "equivalentes migram para C20/C6/C21 (com diesel obrigatorio)."),
        ("comparativo_CO2.png",
         "Figura 2.4 — Emissoes de CO2 (ton/ano) por configuracao",
         "O QUE MOSTRA: emissoes anuais de CO2 (toneladas por ano) "
         "associadas ao consumo de diesel de cada configuracao.\n"
         "COMO LER: como a unica fonte emissora e o diesel, as emissoes "
         "sao proporcionais a fracao de energia atendida pelo diesel. "
         "C1 (so diesel) emite 100 % do baseline; configs 100 % renovavel "
         "puras (C17-C30, Grupos 3-6 do catalogo) emitem 0 % do baseline "
         "MAS apresentam confiabilidade baixa (deficit nao atendido) - "
         "ver Figs 2.7 e 2.8. A solucao OTIMA do MILP v5 (Cap. 4) "
         "obrigatoriamente inclui ~12,5 % de diesel (R8b) como margem "
         "contra incerteza, gerando ~1-2 ton CO2/ano vs ~8-13 do "
         "baseline C1.\n"
         "CONCLUSAO: a transicao para o sistema otimo evita 5-15 ton "
         "CO2/ano por flutuante. Multiplicado pelo numero de "
         "embarcacoes/flutuantes na bacia, e um vetor relevante de "
         "mitigacao."),
        ("comparativo_eta_ex.png",
         "Figura 2.5 — Eficiencia exergetica global por configuracao",
         "O QUE MOSTRA: razao entre a exergia util entregue a carga e a "
         "exergia total consumida (combustivel + irradiacao solar).\n"
         "COMO LER: valores tipicos sao 8-12 % para diesel puro (limitado "
         "pelo ciclo Diesel + atrito + perdas termicas) e 15-25 % para "
         "hibridos (FV adiciona exergia 'gratuita' do sol no "
         "denominador).\n"
         "ATENCAO: diferente do η_ex do motor isolado (Cap. 1, ~38 %), "
         "este e o eta global do sistema, ja diluido pela exergia solar "
         "incidente. Por isso parece baixo — e a metrica correta de SPECO "
         "para sistemas hibridos."),
        ("comparativo_renov.png",
         "Figura 2.6 — Fracao renovavel por configuracao",
         "O QUE MOSTRA: percentual da energia anual atendida por fontes "
         "renovaveis (FV+EOL+HID, sem diesel).\n"
         "COMO LER: C1 (so diesel) = 0 %; configs 100 % renovaveis puras "
         "(C17-C30, Grupos 3-6 do catalogo) chegam a >99 % se o "
         "dimensionamento for suficiente - MAS so atendem 100% da "
         "demanda em condicoes climaticas IDEAIS. Sob incerteza (dias "
         "nublados, seca extrema, vento fraco, falhas), apresentam "
         "deficit. A solucao OTIMA do MILP v5 (Cap. 4) ancora-se em "
         "~87,5 % renovavel + 12,5 % diesel obrigatorio (R8b) - o "
         "diesel cobre a incerteza. Configs hibridas com diesel (C2-"
         "C16, Grupo 2) ficam tipicamente entre 30% e 90% conforme "
         "dimensionamento.\n"
         "CONCLUSAO: junto com confiabilidade, a fracao renovavel e o "
         "criterio socioambiental mais relevante. Sistemas com >80 % "
         "renovavel mas confiabilidade <99 % sao indesejaveis em locais "
         "sem rede de backup."),
        ("fig_familias_comparativo.png",
         "Figura 2.7 — Comparativo entre grupos de configuracao",
         "O QUE MOSTRA: agregacao das 30 configuracoes em 6 grupos do "
         "catalogo: G1 (so diesel - C1), G2 (COM diesel + outras - C2 a "
         "C16), G3 (COM FV sem diesel - C17 a C24), G4 (COM BAT sem "
         "diesel/FV - C25 a C27), G5 (COM EOL sem diesel/FV/BAT - C28-"
         "C29), G6 (so HID - C30). G2 e o unico compativel com filosofia "
         "v5 (motor obrigatorio); a sentinela OTIMO da solucao LP/MILP "
         "mapeia para uma config de G2 sempre.\n"
         "COMO LER: cada grupo e plotado com mediana e dispersao das "
         "suas configuracoes. Permite ver o ganho marginal de cada "
         "componente. Os grupos G3-G6 (sem diesel, 14 configs) sao "
         "marcados como 'compativel_v5 = False' no resumo_global: "
         "servem para mostrar a fronteira teorica sem R8b, mas nao sao "
         "candidatas reais porque violam a restricao de motor "
         "obrigatorio do Cap. 4. Por que essa restricao existe? Para "
         "cobrir INCERTEZA estrutural do flutuante isolado: dias "
         "nublados consecutivos, seca extrema (vazao reduzida), vento "
         "fraco (Manaus < 3 m/s), falhas de equipamento e picos de "
         "demanda extraordinarios. O diesel garante atendimento "
         "nesses cenarios.\n"
         "CONCLUSAO: o salto G2 -> G3..G6 (eliminar diesel) parece "
         "grande no VPL nominal, mas e ILUSORIO: na pratica G3-G6 "
         "apresentam confiabilidade < 92 % (deficit anual de "
         "200-12.000 kWh) - o sistema 'economiza' diesel deixando de "
         "atender a demanda em momentos criticos. Por isso G3-G6 "
         "inteiros aparecem com status_financeiro = Inviavel apos o "
         "filtro de confiabilidade >= 99 %, e a recomendacao final "
         "fica em G2 (com diesel), tipicamente C6 (DIESEL+FV+BAT) ou "
         "C13 (DIESEL+FV+BAT+HID) - vide MILP integrado v5 (Cap. 4)."),
        ("fig_confiabilidade.png",
         "Figura 2.8 — Confiabilidade e deficit anual por configuracao",
         "O QUE MOSTRA: confiabilidade (% de horas/ano com demanda "
         "atendida) no eixo y e deficit anual em kWh nao atendidos no "
         "outro eixo.\n"
         "COMO LER: sistema 100 % confiavel atende toda a demanda em "
         "todas as 8760 h. Sistemas 100 % renovaveis sem reserva (sem "
         "bateria nem diesel) podem ter deficit em sequencias de dias "
         "nublados.\n"
         "CONCLUSAO: o limite operacional e tipicamente 99,5 % de "
         "confiabilidade (~44 h de deficit/ano). Configuracoes que "
         "violam esse limite sao penalizadas no ranking."),
    ]
    for nome, titulo, legenda in comparativos:
        pagina_imagem(pdf, FIG / nome, titulo, legenda)

    # ===== EXTENSOES: Sankey + custo exergetico acumulado =====
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, FIG / f"fig_sankey_exergia_{cen}.png",
            f"Figura 2.SK.{cen} — Sankey exergetico do sistema otimo (C15) — Cenario {cen}",
            legenda=(
                "O QUE MOSTRA: diagrama de fluxo (Sankey) com as larguras "
                "proporcionais aos kW exergeticos. As fontes (Sol e Diesel "
                "quimico) entram a esquerda; passam por conversores (FV e "
                "motor) e/ou armazenamento (Bateria) no meio; e saem na "
                "carga atendida a direita. Larguras fora dos blocos = "
                "perdas/destruicoes locais.\n"
                "COMO LER: cada cor representa um produto exergetico (Sol "
                "amarelo claro; FV eletrico amarelo escuro; Diesel quimico "
                "marrom escuro; Diesel eletrico marrom claro; Bateria "
                "roxo; Carga atendida verde). A largura encolhe a cada "
                "etapa proporcionalmente as perdas. As anotacoes laterais "
                "indicam quanto se perde em cada conversor (ex.: motor "
                "diesel descarta ~64 % da exergia quimica como calor de "
                "escape + atrito).\n"
                "CONCLUSAO: e a representacao visual canonica do SPECO. "
                "Mostra de forma intuitiva onde a exergia se concentra "
                "(carga = produto util) e onde se perde (radiacao nao "
                "aproveitada pelo FV, calor descartado pelo diesel, "
                "round-trip da bateria). A largura final do bloco verde "
                "(carga) dividida pela soma das larguras de entrada (sol "
                "+ diesel) = eta_ex global (mostrado no titulo)."
            ),
        )

    # === Tabela Tsatsaronis completa (10 indicadores x componente) ===
    pagina_imagem(
        pdf, FIG / "fig_tabela_tsatsaronis.png",
        "Figura 2.TS — Tabela exergoeconomica padrao Tsatsaronis (10 indicadores)",
        legenda=(
            "O QUE MOSTRA: as 3 tabelas (uma por cenario) trazem os "
            "10 indicadores classicos do SPECO de Tsatsaronis (1993) "
            "para cada componente do sistema otimo C15: Ex_F (exergia "
            "do insumo), Ex_P (do produto util), Ex_D (destruida), "
            "y_D (taxa de destruicao), eta_ex (eficiencia exergetica), "
            "c_F (custo unitario do insumo), c_P (do produto), C_D "
            "(custo da destruicao R$/h), f_k (fator exergoeconomico) "
            "e r_k (razao de melhoria).\n"
            "COMO LER: o componente com maior y_D e o maior 'sumidouro "
            "de exergia' do sistema. f_k alto + y_D baixo = "
            "componente caro mas eficiente; f_k baixo + y_D alto = "
            "candidato a substituicao tecnologica. r_k pequeno = "
            "componente economicamente eficiente; r_k grande = ha "
            "potencial de melhoria. c_F = 0 indica insumo gratis (sol).\n"
            "CONCLUSAO: tabela-padrao da literatura SPECO (Tsatsaronis "
            "1993, Lazzaretto-Tsatsaronis 2006). Permite a banca "
            "auditar o sistema componente a componente. Tipicamente "
            "FV tem r_k -> infinito (insumo gratis), Diesel tem o "
            "maior y_D (irreversibilidade da combustao), Bateria tem "
            "o maior f_k (CAPEX dominante)."
        ),
    )

    pagina_imagem(
        pdf, FIG / "fig_custo_exergetico_acumulado.png",
        "Figura 2.CP — Custo exergetico acumulado c_p,k por produto",
        legenda=(
            "O QUE MOSTRA: a esquerda, custo especifico de exergia (R$ "
            "por kWh exergetico) de cada produto intermediario do sistema "
            "C15: FV consumido diretamente, energia que sai da Bateria, "
            "Diesel eletrico e o agregado do Sistema (carga). A direita, "
            "share energetico (% da carga atendida) atribuivel a cada "
            "fonte.\n"
            "COMO LER: a hierarquia de custo segue tipicamente o padrao "
            "c_p_FV_direto < c_p_BAT < c_p_DSL. FV direto e o produto "
            "mais barato porque nao paga combustivel nem perde no "
            "round-trip. A bateria e mais cara que FV direto porque "
            "soma o custo do FV consumido para carrega-la + CAPEX da "
            "propria bateria + ~5 % de perdas round-trip. Diesel e o "
            "mais caro do Rio Negro pelo combustivel a 11 R$/L.\n"
            "CONCLUSAO: justifica termodinamicamente por que o LP "
            "elimina o diesel (fonte cara) e prefere FV+BAT. O "
            "c_p,carga global (verde) e a media ponderada dos "
            "c_p,k individuais pelos shares energeticos da carga."
        ),
    )

    # ===== Por cenario: cex_fontes, composicao_custos, fk_yD =====
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, FIG / f"cex_fontes_{cen}.png",
            f"Figura 2.9.{cen} — Cenario {cen}: custo exergetico por fonte (c_ex_k)",
            legenda=(
                f"O QUE MOSTRA: c_ex desagregado por fonte (FV, EOL, BAT, "
                f"Diesel) em cada configuracao do Cenario {cen}.\n"
                "COMO LER: cada barra e empilhada por fonte. Diesel "
                "sempre aparece com c_ex alto (~1,5-2,0 R$/kWh) por "
                "causa do combustivel; FV tem c_ex baixo (0,2-0,4 "
                "R$/kWh) porque so paga CAPEX; bateria fica intermediaria "
                "(0,5-0,8 R$/kWh) com CAPEX + perdas round-trip.\n"
                "CONCLUSAO: a participacao do diesel no c_ex global e "
                "desproporcionalmente alta em relacao a sua participacao "
                "energetica — mostra onde focar a otimizacao."
            ),
        )
        pagina_imagem(
            pdf, FIG / f"composicao_custos_{cen}.png",
            f"Figura 2.10.{cen} — Cenario {cen}: composicao dos custos anualizados",
            legenda=(
                f"O QUE MOSTRA: pizza ou barra empilhada da composicao "
                f"do custo total anual por categoria (CAPEX anualizado, "
                f"O&M, combustivel, custo ambiental) para cada "
                f"configuracao do Cenario {cen}.\n"
                "COMO LER: configuracoes ricas em diesel sao dominadas "
                "pelo combustivel (~60-70 % do custo total). "
                "Configuracoes ricas em FV/BAT sao dominadas pelo CAPEX "
                "anualizado (~70-80 % do custo).\n"
                "CONCLUSAO: indica onde focar para reduzir custo: se "
                "CAPEX domina, vale a pena negociar precos de "
                "equipamento; se combustivel domina, vale a pena "
                "investir em mais FV/BAT."
            ),
        )
        pagina_imagem(
            pdf, FIG / f"fk_yD_{cen}.png",
            f"Figura 2.11.{cen} — Cenario {cen}: fator exergoeconomico f_k e taxa de destruicao y_D",
            legenda=(
                "O QUE MOSTRA: dois indicadores classicos do SPECO por "
                "componente (FV, EOL, BAT, Diesel). f_k = peso do CAPEX "
                "no custo total daquele componente; y_D = fracao da "
                "exergia destruida por aquele componente.\n"
                "COMO LER: alto f_k + baixo y_D = componente caro mas "
                "eficiente (tipico de FV de qualidade). Baixo f_k + "
                "alto y_D = componente barato mas dissipativo (tipico "
                "do diesel — combustivel quase todo desperdicado em "
                "calor).\n"
                "CONCLUSAO: orienta decisoes de melhoria — se um "
                "componente tem y_D alto E e barato, investir em "
                "tecnologia melhor compensa; se ja e caro, esta "
                "saturado."
            ),
        )

    # ===== Projecoes 15 anos =====
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, FIG / f"projecao_LCOE_{cen}.png",
            f"Figura 2.12.{cen} — Cenario {cen}: projecao de LCOE ao longo de 15 anos",
            legenda=(
                "O QUE MOSTRA: evolucao do LCOE ano a ano para cada "
                "configuracao ao longo do horizonte de 15 anos.\n"
                "COMO LER: LCOE pode diminuir (CAPEX ja amortizado) ou "
                "aumentar (degradacao FV de 0,5 %/a, troca de bateria "
                "no ano 12, inflacao do diesel). Sistemas com bateria "
                "tem 'degrau' no ano 12 quando precisam de "
                "substituicao.\n"
                "CONCLUSAO: configuracoes com LCOE estavel sao "
                "preferenciais para flutuantes que precisam previsao "
                "de custo operacional."
            ),
        )
        pagina_imagem(
            pdf, FIG / f"projecao_VPL_{cen}.png",
            f"Figura 2.13.{cen} — Cenario {cen}: projecao de VPL ao longo de 15 anos",
            legenda=(
                "O QUE MOSTRA: curva de VPL acumulado para cada "
                "configuracao em relacao ao baseline diesel puro.\n"
                "COMO LER: o cruzamento com o eixo zero define o "
                "PAYBACK SIMPLES. Curvas crescentes mostram economia "
                "anual sustentada.\n"
                "CONCLUSAO: configuracoes com payback < 7 anos "
                "tipicamente sao consideradas viaveis para projetos "
                "off-grid; payback < 4 anos e excelente."
            ),
        )

    # ===== Despachos horarios representativos =====
    for cen in ("A", "B", "C"):
        for cfg in ("C1", "C8", "C14", "C15"):
            pagina_imagem(
                pdf, FIG / f"despacho_{cen}_{cfg}.png",
                f"Figura 2.14.{cen}.{cfg} — Cenario {cen} / {cfg}: despacho horario (dia 180)",
                legenda=(
                    f"O QUE MOSTRA: como cada fonte (FV, BAT, Diesel) "
                    f"atende a demanda hora a hora em um dia "
                    f"representativo de inverno seco (dia 180 = "
                    f"meados de junho).\n"
                    f"COMO LER: a area amarela (FV) so existe das 6h "
                    f"as 18h e tem perfil em forma de sino. A area "
                    f"verde (BAT descarga) cobre o pico de carga "
                    f"noturno usando energia carregada de dia. A "
                    f"area cinza (diesel) so aparece quando FV e BAT "
                    f"nao bastam.\n"
                    f"CONCLUSAO: configuracao {cfg} no cenario {cen} "
                    f"mostra como o dimensionamento decide quando "
                    f"recorrer ao diesel — em C15 ele praticamente "
                    f"nao aparece."
                ),
            )

    # ===== Tabelas =====
    arq = TAB / "tabela_exergoeconomica_comparativa.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        cols = [
            "cenario", "codigo_config", "familia", "configuracao",
            "c_ex_global_R_kWh", "eta_ex_global_pct",
            "confiabilidade_pct", "deficit_anual_kWh",
            "share_FV_%", "share_EOL_%", "share_Diesel_%",
            "VPL_R", "horizonte_anos", "rank_exergoeconomico",
        ]
        cols = [c for c in cols if c in df.columns]
        pagina_tabela(
            pdf, df.sort_values(["cenario", "rank_exergoeconomico"]),
            titulo="Tabela 2.1 — Comparativo exergoeconomico (ranqueado por c_ex)",
            colunas=cols,
            legenda=(
                "O QUE MOSTRA: principais indicadores das 93 combinacoes "
                "(31 configs x 3 cenarios), ordenadas por c_ex crescente "
                "dentro de cada cenario. Colunas-chave: c_ex_global "
                "(R$/kWh_ex, indicador-chave SPECO); eta_ex_global "
                "(eficiencia exergetica do sistema); confiabilidade "
                "(% horas atendidas); shares (% energetico de cada "
                "fonte, incluindo hidrocinetica); VPL_R em reais; rank "
                "(posicao no ranking).\n"
                "COMO LER: rank=1 e a melhor configuracao do cenario "
                "(menor c_ex). VPL > 0 = financeiramente viavel.\n"
                "CONCLUSAO: serve como tabela mestre para comparacao "
                "exaustiva. As 3-5 primeiras de cada cenario "
                "tipicamente sao C10 (FV+BAT), C14 (FV+EOL+BAT), C29 "
                "(HID+FV+BAT) e C15 (CONFIG OTIMA do MILP)."
            ),
            retrato=False,
        )

    arq = TAB / "resumo_global.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        cols = [
            "cenario", "codigo_config", "familia", "CAPEX_R",
            "LCOE_ano1_R_kWh", "LCOE_medio15a_R_kWh",
            "c_ex_global_R_kWh", "eta_ex_global",
            "VPL_15a_R", "payback_simples_anos", "payback_descontado_anos",
            "fracao_renovavel", "confiabilidade_pct",
            "CO2_ton_ano", "CO2_15a_ton",
        ]
        cols = [c for c in cols if c in df.columns]
        pagina_tabela(
            pdf, df, colunas=cols,
            titulo="Tabela 2.2 — Resumo global (31 configs x 3 cenarios)",
            legenda=(
                "O QUE MOSTRA: visao executiva com CAPEX (R$), LCOE "
                "ano 1 e medio 15a (R$/kWh), c_ex global (R$/kWh_ex), "
                "VPL 15a (R$), payback simples e DESCONTADO (anos), "
                "fracao renovavel, confiabilidade (%) e emissoes CO2 "
                "(ton/ano e total 15 anos).\n"
                "COMO LER: linha por linha, ja inclui o trade-off entre "
                "investimento e operacao. Colunas economicas (LCOE, "
                "VPL, payback) e ambientais (renov, CO2) lado a lado. "
                "Payback simples ignora taxa de desconto; payback "
                "descontado considera valor do dinheiro no tempo (mais "
                "conservador, sempre maior). Diferenca entre os dois "
                "indica a 'penalidade' do tempo no investimento.\n"
                "CONCLUSAO: serve para apresentar resultados a "
                "tomadores de decisao nao-tecnicos. Recomenda-se ler "
                "junto com a Tabela 2.1. Payback descontado < 8 anos = "
                "investimento atraente para flutuantes off-grid."
            ),
            retrato=False,
        )

    for cen in ("A", "B", "C"):
        arq = TAB / f"exergoeconomia_{cen}.csv"
        if arq.exists():
            df = pd.read_csv(arq)
            pagina_tabela(
                pdf, df,
                titulo=f"Tabela 2.3.{cen} — Detalhe exergoeconomico — Cenario {cen}",
                legenda=(
                    f"O QUE MOSTRA: metricas detalhadas por fonte (FV, "
                    f"EOL, BAT, Diesel) para cada configuracao do "
                    f"cenario {cen}: CAPEX, custo anualizado, exergia "
                    f"produzida, c_ex_k (custo especifico de exergia "
                    f"daquela fonte), f_k (fator exergoeconomico), y_D "
                    f"(taxa de destruicao de exergia).\n"
                    "COMO LER: fonte por fonte, permite identificar "
                    "qual componente domina o custo ou a destruicao "
                    "exergetica. f_k alto + y_D baixo = componente "
                    "valioso; f_k baixo + y_D alto = candidato a "
                    "substituicao tecnologica.\n"
                    "CONCLUSAO: tabela de referencia para auditoria "
                    "exergoeconomica componente a componente."
                ),
                retrato=False,
            )

    # === NOVAS EXTENSOES DA EXERGOECONOMIA ===

    # Figura 2.PR — Projecao c_ex(t) ao longo de 15 anos
    pagina_imagem(
        pdf, FIG / "fig_projecao_cex_15anos.png",
        "Figura 2.PR — Projecao do c_ex ao longo de 15 anos (config otima OTIMO ~ C6)",
        legenda=(
            "O QUE MOSTRA: evolucao do custo especifico de exergia c_ex "
            "ano a ano para a configuracao OTIMA (sentinela 'OTIMO') nos 3 cenarios. "
            "Estrelas marcam o ano 12 (troca da bateria, com CAPEX "
            "extra).\n"
            "COMO LER: c_ex tipicamente sobe lentamente (degradacao "
            "FV ~0,5%/ano = menos exergia produzida) ate o ano 12, "
            "salta no ano 12 (troca BAT) e volta a subir. Cenarios "
            "com mais demanda noturna (B) sao mais sensiveis a troca "
            "da BAT.\n"
            "CONCLUSAO: justifica o uso de c_ex MEDIO 15a (em vez "
            "do c_ex ano 1) como metrica de comparacao. A degradacao "
            "+ troca BAT podem aumentar c_ex em 10-25 % ao longo "
            "do horizonte."
        ),
    )

    # Figura 2.PA — Pareto c_ex x CO2
    pagina_imagem(
        pdf, FIG / "fig_pareto_cex_co2.png",
        "Figura 2.PA — Pareto c_ex x CO2 (trade-off custo x emissoes)",
        legenda=(
            "O QUE MOSTRA: scatter de cada configuracao no plano "
            "(CO2_ton/ano, c_ex). Cores distinguem cenarios; marcadores "
            "distinguem grupos do catalogo (G1=so diesel, G2=com "
            "diesel, G3=com FV sem diesel, ..., G6=so HID). Linha "
            "tracejada = fronteira de Pareto (configuracoes "
            "nao-dominadas).\n"
            "COMO LER: configuracoes na fronteira sao otimas em pelo "
            "menos um sentido (custo OU emissao); fora da fronteira "
            "sao dominadas. O gradiente da fronteira indica o 'preco "
            "marginal de descarbonizacao' — quanto custa cada tonelada "
            "adicional evitada.\n"
            "CONCLUSAO: na figura (MILP sazonal sem R9, fronteira "
            "teorica), a solucao OTIMA coincide com configs renovaveis "
            "puras do Grupo 3 (C17-C24: COM FV sem diesel) no canto "
            "inferior esquerdo. Em v5 (Cap. 4, com R8b) o ponto v5 se "
            "desloca "
            "ligeiramente para a direita (CO2 > 0) porque o diesel "
            "obrigatorio cobre ~12,5 % da demanda."
        ),
    )

    # Figuras 2.24h — Perfil 24h sazonal (1 por cenario)
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, FIG / f"fig_perfil_24h_sazonal_{cen}.png",
            f"Figura 2.24h.{cen} — Perfil sazonal 24h (Cenario {cen}, config otima)",
            legenda=(
                f"O QUE MOSTRA: 4 paineis (verao/outono/inverno/"
                f"primavera) com a operacao tipica de 24h da config "
                f"otima do MILP SAZONAL (C15 mapeado para topologia "
                f"FV+BAT) no Cenario {cen}. Cada painel mostra: "
                f"FV (amarelo, sino diurno), Bateria descarregando "
                f"(roxo, picos noturnos), Diesel (marrom, raro), e "
                f"a curva de Demanda (linha preta).\n"
                f"COMO LER: este perfil reflete o MILP sazonal SEM "
                f"R9 (fronteira teorica): operacao quase totalmente "
                f"em FV+BAT; diesel so em sequencias anomalas de "
                f"baixa irradiacao (raros). Na filosofia v5 (Cap. 4) "
                f"o motor opera ~1.000-1.500h/ano cobrindo 12,5% da "
                f"demanda. A bateria nivela o pico noturno usando a "
                f"energia armazenada durante o dia.\n"
                f"CONCLUSAO: confirma a viabilidade operacional do "
                f"sistema renovavel ao longo do ano. Cenarios mais "
                f"diurnos (A=posto) demandam menos bateria; "
                f"cenarios mais noturnos (B=moradia) demandam "
                f"bateria maior."
            ),
        )

    # Figura 2.CO2 — CO2 evitado + custo social
    pagina_imagem(
        pdf, FIG / "fig_co2_custo_social.png",
        "Figura 2.CO2 — CO2 evitado (rigoroso) + custo social do carbono",
        legenda=(
            "O QUE MOSTRA: a esquerda, emissoes anuais de CO2 do "
            "diesel puro (C1) vs do otimo (C15) e a diferenca "
            "(EVITADO). A direita, valor monetario do carbono "
            "evitado em R$ mil/ano usando preco social = R$ 200/ton "
            "CO2.\n"
            "COMO LER: CO2 e calculado por ESTEQUIOMETRIA pura "
            "(C+O2->CO2, balanco atomico) — nao e estimativa, e "
            "lei de conservacao. Erro tipico < 2 %. Custo social = "
            "CO2_evitado x preco_carbono (preco IPCC/Banco Mundial "
            "tipico para impacto climatico).\n"
            "DISCLAIMER METODOLOGICO: NOx e fuligem nao foram "
            "incluidos quantitativamente porque seu calculo via "
            "modelo 0D tem incerteza alta (Zeldovich da NOx +/- "
            "30-50 %; modelo de fuligem so produz indices "
            "relativos). Optou-se por reportar apenas CO2 (rigoroso) "
            "e moneta-lo via preco social, evitando 'estimativas "
            "frageis'.\n"
            "CONCLUSAO: cada flutuante migrado para FV+BAT evita "
            "5-10 ton CO2/ano = R$ 1k-2k/ano em valor social. "
            "Multiplicado pela frota fluvial amazonica, e um "
            "vetor mensuravel de mitigacao."
        ),
    )

    # Figura 2.RR — Risco x Retorno
    pagina_imagem(
        pdf, FIG / "fig_risco_retorno.png",
        "Figura 2.RR — Risco x Retorno (Monte Carlo): media x desvio padrao do c_ex",
        legenda=(
            "O QUE MOSTRA: cada cenario plotado como (sigma_c_ex, "
            "media_c_ex), extraidos das ~500 amostras do Monte Carlo. "
            "Eixo y invertido (menor c_ex no topo) — assim ideal e "
            "canto SUPERIOR ESQUERDO (baixo custo + baixa "
            "variancia).\n"
            "COMO LER: configuracoes no canto superior esquerdo "
            "sao 'dominantes' — entregam menor c_ex medio com menor "
            "incerteza propagada. Mover-se para a direita = mais "
            "risco; mover-se para baixo = pior c_ex medio.\n"
            "CONCLUSAO: argumento ESTILO MARKOWITZ adaptado para "
            "exergoeconomia. Permite responder 'qual cenario tem "
            "melhor relacao custo-risco?'. Tipicamente o cenario "
            "com maior demanda anual (A) tem menor sigma_c_ex "
            "(efeito de diluicao do CAPEX)."
        ),
    )

    # Figura 2.SH — Shares percentuais empilhados (visualizacao da Tab 2.4)
    pagina_imagem(
        pdf, FIG / "fig_shares_percentuais.png",
        "Figura 2.SH — Composicao percentual visual de cada configuracao "
        "(visualizacao grafica da Tabela 2.4)",
        legenda=(
            "O QUE MOSTRA: 3 paineis (1 por cenario) com barras "
            "empilhadas mostrando a composicao percentual da demanda "
            "anual por fonte (FV, Eolica, Hidrocinetica, Diesel) para "
            "as 30 configuracoes C1-C30. Eolica e mantida nas barras "
            "(mesmo que = 0 %) para evidenciar configuracoes que "
            "tentaram incluir vento, mas tiveram contribuicao zerada no "
            "modo Rio Negro. Eventual deficit (vermelho) aparece quando "
            "a configuracao nao consegue atender 100 % da demanda.\n"
            "COMO LER: barras dominadas por marrom (Diesel) = "
            "configuracoes com baixa fracao renovavel. Barras "
            "dominadas por amarelo (FV) + azul (HID) = altamente "
            "renovaveis. Configs com bateria + FV (C10/C14 sem hidro, "
            "C25/C29/C31 com hidro) e a config OTIMA C15 sao as mais "
            "amarelas/azuis. Compare as alturas e visualmente entenda "
            "o trade-off entre cenarios.\n"
            "CONCLUSAO: visualizacao IMEDIATA do que a Tabela 2.4 "
            "mostra em forma numerica. Permite identificar de relance "
            "qual configuracao tem qual perfil energetico, sem "
            "decifrar a tabela completa."
        ),
    )

    arq = TAB / "percentuais_todas_configs.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        # Renomeia colunas para versao mais curta + seleciona principais
        renomes = {
            "codigo_config": "Cod",
            "configuracao": "Config",
            "cenario": "Cen",
            "familia": "Fam",
            "kWp_FV": "FV_kWp",
            "kWh_BAT_instalado": "BAT_kWh",
            "kW_EOL": "EOL_kW",
            "E_carga_kWh_ano": "E_dem",
            "E_FV_kWh_ano": "E_FV",
            "E_EOL_kWh_ano": "E_EOL",
            "E_Diesel_kWh_ano": "E_Dsl",
            "share_FV_%": "%FV",
            "share_EOL_%": "%EOL",
            "share_Diesel_%": "%Dsl",
            "confiabilidade_%": "Conf%",
            "deficit_kWh_ano": "Defc",
            "bat_throughput_kWh_ano": "BAT_thr",
            "bat_ciclos_equiv_ano": "Ciclos",
            "perdas_bat_kWh_ano": "BAT_perd",
            "curtailment_FV_kWh_ano": "Curt_FV",
            "curtailment_EOL_kWh_ano": "Curt_EOL",
        }
        df_disp = df.rename(columns=renomes)
        # Seleciona principais (omite redundantes)
        cols_essenciais = [
            "Cod", "Cen", "Fam",
            "FV_kWp", "BAT_kWh", "EOL_kW",
            "E_dem", "E_FV", "E_EOL", "E_Dsl",
            "%FV", "%EOL", "%Dsl",
            "Conf%", "Defc",
            "Ciclos", "BAT_perd",
            "Curt_FV", "Curt_EOL",
        ]
        cols_essenciais = [c for c in cols_essenciais if c in df_disp.columns]

        pagina_tabela(
            pdf, df_disp,
            titulo="Tabela 2.4 — Percentuais de participacao por configuracao",
            colunas=cols_essenciais,
            legenda=(
                "O QUE MOSTRA: para cada combinacao cenario x "
                "configuracao (93 linhas = 31 configs x 3 cenarios): "
                "capacidade instalada (FV_kWp, BAT_kWh, EOL_kW, "
                "HID_kW), energia anual entregue por fonte (E_*), "
                "shares percentuais (%*), confiabilidade, deficit, "
                "ciclos da bateria e curtailment.\n"
                "DICIONARIO DE VARIAVEIS:\n"
                "  Cod = codigo C1-C30 da configuracao  |  Cen = "
                "cenario A/B/C  |  Grp = grupo (1=so diesel, 2=com "
                "diesel, 3=com FV s/diesel, 4=com BAT s/diesel/FV, "
                "5=com EOL, 6=so HID)\n"
                "  FV_kWp = potencia FV instalada  |  BAT_kWh = "
                "capacidade da bateria  |  EOL_kW = potencia eolica  | "
                "HID_kW = potencia hidrocinetica\n"
                "  E_dem = demanda anual da carga (kWh/ano)  |  E_FV "
                "/ E_EOL / E_HID / E_Dsl = energia anual entregue por "
                "cada fonte (kWh/ano)\n"
                "  %FV / %EOL / %HID = share de cada fonte renovavel "
                "em % da demanda atendida  |  %Dsl = share do diesel\n"
                "  Conf% = confiabilidade (% horas/ano com demanda "
                "atendida)  |  Defc = deficit anual em kWh nao "
                "atendidos\n"
                "  Ciclos = ciclos equivalentes/ano da bateria  |  "
                "BAT_perd = perdas round-trip da bateria (kWh/ano)\n"
                "  Curt_FV / Curt_EOL = energia FV/EOL desperdicada "
                "por curtailment (kWh/ano)"
            ),
            retrato=False,
            max_rows_per_page=23,
        )


# --------------------------------------------------------------------- #
# Capitulo 3 — Otimizacao / Programacao Linear + pos-analises
# --------------------------------------------------------------------- #
def capitulo_otimizacao(pdf: PdfPages) -> None:
    pagina_secao(
        pdf, "3", "Otimizacao / MILP sazonal (HiGHS)",
        descricao=(
            "Problema de Programacao Linear Inteira Mista (MILP) sazonal "
            "com 17 variaveis de decisao: 4 capacidades (x_FV em kWp, "
            "x_BAT em kWh, x_EOL em kW, x_HID em kW da hidrocinetica), 1 "
            "binario (y_dsl - diesel ON/OFF) e 12 fluxos sazonais "
            "(6 por estacao: E_fv_dir_s, E_fv_bat_s, E_eol_s, E_hid_s, "
            "E_bat_s_s, E_dsl_s). 15 restricoes (R1-R6 por estacao "
            "+ R5 anual + R7/R8 acoplamento binario). Decomposicao sazonal "
            "Manaus: umida (Dez-Mai, GHI ~4,5 kWh/m2/dia) vs seca "
            "(Jun-Nov, ~5,4 kWh/m2/dia). Funcao objetivo: minimizar o "
            "custo anualizado total (CAPEX*CRF + O&M + combustivel + "
            "ambiental + custo de partidas do diesel). Resolvido com "
            "scipy.optimize.milp metodo HiGHS branch-and-bound (~0,05s "
            "por cenario). Apos o otimo, o dimensionamento e levado de "
            "volta ao despacho horario (8760 h) para verificacao de "
            "confiabilidade e nova avaliacao SPECO. Em paralelo, o LP "
            "horario 8760h (61.324 variaveis, ~8s) serve como gold "
            "standard com SoC dinamico hora-a-hora. Modo Rio Negro: "
            "x_EOL = 0 forcado (vento medio Manaus < 3 m/s).\n\n"
            "DUALIDADE de C15: o resultado deste MILP recebe o rotulo "
            "config_otima='OTIMO' (sentinela), mas a topologia REAL e "
            "armazenada em config_equivalente in {C1..C14, C16..C31} "
            "via funcao identificar_equivalente() (que exclui C15 do "
            "lookup para nao se auto-referenciar). Logo, nas tabelas "
            "tabela_otimizacao.csv e tabela_otimizacao_integrada.csv "
            "voce ve sempre C15 + uma das outras 30 configs como "
            "equivalente fisico. Nao confundir com C23 que tem a mesma "
            "lista de fontes habilitadas: C15 usa capacidades otimizadas, "
            "C23 usa capacidades nominais do sistema padrao."
        ),
        bullets=[
            "4 capacidades: x_FV [kWp], x_BAT [kWh], x_EOL [kW], "
            "x_HID [kW] (continuos)",
            "1 binario: y_dsl in {0,1} — diesel ON/OFF anual (item 4)",
            "12 fluxos sazonais por estacao s in {umida, seca}: "
            "E_fv_dir_s, E_fv_bat_s, E_eol_s, E_hid_s, E_bat_s_s, "
            "E_dsl_s [kWh/ano]",
            "R1/R2/R3/R3_hid: limites de geracao FV, EOL, hidrocinetica "
            "e fracao direta diurna",
            "R4: round-trip da bateria (eta_rt = 0,95)",
            "R5: ciclos anuais x DoD x throughput da bateria (anual)",
            "R6: balanco sazonal (atendimento integral da demanda por "
            "estacao)",
            "R7/R8: Big-M y_dsl x E_dsl_max + carga minima 30 % por "
            "100h/ano se y_dsl=1",
            "CRFs por equipamento: FV 25 a; EOL 20 a; BAT 12 a; "
            "HID 20 a; DSL 15 a",
            "Horizonte base 15 anos (sensibilidade em 10/15/25 a)",
        ],
    )

    # === DIAGRAMA DIDATICO DO PROBLEMA LP (entrada) ===
    pagina_imagem(
        pdf, FIG / "fig_diagrama_lp.png",
        "Figura 3.0 — Diagrama conceitual do MILP sazonal",
        legenda=(
            "O QUE MOSTRA: estrutura completa do MILP em uma unica figura — "
            "17 variaveis (4 capacidades + 1 binario + 12 fluxos sazonais), "
            "15 restricoes fisicas agregadas em 9 classes, parametros "
            "exogenos (TMY + economia), funcao objetivo (minimizar custo "
            "anualizado) e saidas (dimensionamento otimo + duais da "
            "relaxacao LP + verificacao horaria pos-otimo).\n"
            "COMO LER: ler de cima para baixo, esquerda para direita. "
            "Setas indicam dependencias — restricoes recebem variaveis e "
            "parametros, objetivo agrega tudo, saidas vem do solver. As "
            "cores diferenciam: azul = dimensionamento, laranja = fluxo, "
            "vermelho = restricao, verde = objetivo, amarelo = exogenos.\n"
            "CONCLUSAO: figura de referencia para defesa — permite explicar "
            "todo o problema sem precisar abrir o codigo. Mostra que o MILP "
            "sazonal e um problema convexo de pequena dimensao (17 vars, "
            "15 restr) que o HiGHS branch-and-bound resolve em ~50 ms."
        ),
    )

    # === Figuras principais da otimizacao ===
    pagina_imagem(
        pdf, FIG / "fig_otimizacao.png",
        "Figura 3.1 — Resultado da otimizacao MILP: dimensionamento otimo por cenario",
        legenda=(
            "O QUE MOSTRA: dimensionamento otimo de FV (kWp), BAT (kWh), "
            "EOL (kW) e HID (kW) lado a lado para os 3 cenarios (A, B, C), "
            "obtido pela minimizacao do custo anualizado.\n"
            "COMO LER: barras agrupadas por cenario. EOL = 0 em todos "
            "os cenarios confirma que o filtro do modo Rio Negro "
            "desativou eolica corretamente. A razao kWh_BAT / kWp_FV "
            "fica tipicamente em 1-3 (regra empirica off-grid: "
            "armazenamento de meio dia de geracao). HID > 0 aparece "
            "em A e C (config equivalente C29 HID+FV+BAT); HID = 0 "
            "em B (config equivalente C10 FV+BAT puro).\n"
            "CONCLUSAO: o tamanho da carga determina o tamanho do "
            "sistema — A (12 000 kWh/a) demanda ~5,4 kWp + 0,9 kW HID; "
            "B (2 400 kWh/a) demanda ~1,6 kWp + 8,9 kWh BAT (sem hidro); "
            "C (9 000 kWh/a) demanda ~4,0 kWp + 0,9 kW HID. Resposta "
            "praticamente linear com a demanda anual."
        ),
    )
    pagina_imagem(
        pdf, FIG / "fig_sensibilidade_horizonte.png",
        "Figura 3.2 — Sensibilidade do otimo ao horizonte de avaliacao (10/15/25 a)",
        legenda=(
            "O QUE MOSTRA: como o (kWp_FV*, kWh_BAT*, c_ex*) otimo "
            "muda com o horizonte de avaliacao economica (10, 15, 25 "
            "anos).\n"
            "COMO LER: horizontes maiores favorecem CAPEX maior (mais "
            "FV e BAT) porque amortizam o investimento por mais anos "
            "de operacao. c_ex tambem cai com horizonte mais longo, "
            "ja que a parcela CAPEX/ano diminui.\n"
            "CONCLUSAO: a escolha do horizonte importa. 15 anos e o "
            "padrao da literatura de geracao distribuida (NREL, IEA); "
            "25 anos e a vida util tecnica do FV. Resultados "
            "consistentes em todos os horizontes indicam robustez do "
            "otimo."
        ),
    )
    pagina_imagem(
        pdf, FIG / "fig_stress_c4_vs_c5.png",
        "Figura 3.3 — Teste de stress: diesel + FV (C4) vs FV + BAT (C5)",
        legenda=(
            "O QUE MOSTRA: comparacao do custo anualizado de C4 "
            "(diesel + FV sem bateria) vs C5 (FV + BAT sem diesel) "
            "ao variar parametros economicos como preco do diesel "
            "ou CAPEX da bateria.\n"
            "COMO LER: as duas curvas se cruzam em algum ponto de "
            "breakeven. Se o ponto de cruzamento esta longe do valor "
            "atual de mercado, a escolha entre C4 e C5 e robusta; se "
            "esta proximo, pequenas variacoes podem inverter a "
            "preferencia.\n"
            "CONCLUSAO: identifica em que condicao economica vale "
            "trocar diesel por bateria. Util para tomadores de "
            "decisao avaliarem o risco de cenarios futuros."
        ),
    )

    # === Tabelas de otimizacao ===
    arq = TAB / "tabela_otimizacao.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        cols = [
            "cenario", "codigo_config", "config_equivalente",
            "horizonte_anos", "kWp_FV_otimo", "kWh_BAT_otimo",
            "kW_EOL_otimo", "CAPEX_R", "custo_anual_LP_R",
            "c_ex_LP_R_kWh", "c_ex_pos_otimo_R_kWh",
            "fracao_renovavel_real", "confiabilidade_pct",
            "deficit_anual_kWh", "VPL_R",
            "payback_simples_anos", "payback_descontado_anos",
        ]
        cols = [c for c in cols if c in df.columns]
        pagina_tabela(
            pdf, df, colunas=cols,
            titulo="Tabela 3.1 — Resultado da otimizacao MILP (C15) por cenario",
            legenda=(
                "O QUE MOSTRA: resultado completo da otimizacao por "
                "cenario: dimensionamento otimo (kWp_FV, kWh_BAT, "
                "kW_EOL, kW_HID); CAPEX e custo anualizado; c_ex pelo "
                "MILP (sem verificar despacho horario) vs c_ex pos-otimo "
                "(apos rodar despacho horario com o dimensionamento "
                "otimo); fracao renovavel real, confiabilidade, "
                "deficit, VPL e payback. Coluna config_equivalente "
                "identifica em qual config nominal C1-C30 o otimo cai.\n"
                "COMO LER: a comparacao c_ex_LP vs c_ex_pos_otimo "
                "valida o MILP. Se sao proximos (delta < 5 %), o "
                "modelo agregado representa bem a operacao horaria. "
                "Confiabilidade > 99,5 % indica dimensionamento "
                "saudavel. No MILP sazonal SEM R9, Cen A e C "
                "mapeiam para C29 (HID+FV+BAT) e Cen B para C10 "
                "(FV+BAT puro). Com R9 (alpha=12,5%, default desde v5), "
                "os equivalentes migram para C20 (DIESEL+HID+FV), C6 "
                "(DIESEL+FV+BAT) e C21 (DIESEL+HID+FV+BAT) "
                "respectivamente.\n"
                "CONCLUSAO: tabela-chave do TCC. A configuracao "
                "recomendada para implantacao e a do MILP integrado "
                "v5 (Cap. 4), que reflete a confiabilidade real."
            ),
            retrato=False,
        )

    arq = TAB / "tabela_sensibilidade_horizonte.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3.2 — Sensibilidade ao horizonte de avaliacao",
            legenda=(
                "O QUE MOSTRA: dimensionamento e c_ex otimos para "
                "horizontes de 10, 15 e 25 anos por cenario.\n"
                "COMO LER: variacao percentual de FV e BAT entre "
                "horizontes. Variacao < 20 % = otimo robusto; >40 % "
                "= sensivel a hipoteses temporais.\n"
                "CONCLUSAO: complementa a Figura 3.2 com numeros "
                "exatos."
            ),
            retrato=False,
        )

    arq = TAB / "tabela_stress.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3.3 — Teste de stress: topologias com diesel como backup",
            legenda=(
                "O QUE MOSTRA: comparacao de topologias forcadas a "
                "manter diesel ativo (como reserva), usando o LP com "
                "x_DSL > 0 obrigatorio.\n"
                "COMO LER: o custo dessas topologias e necessariamente "
                ">= que o otimo livre do LP sazonal sem R9 (C15 mapeado "
                "para FV+BAT puro) — quanto maior a diferenca, maior "
                "o 'preco da seguranca' de manter diesel.\n"
                "CONCLUSAO: a filosofia v5 (Cap. 4) calibrou esse "
                "premio em alpha = 12,5 % (restricao R8b), valor "
                "intermediario que reflete a incerteza climatica real "
                "calibrada pelo LP horario 8760h."
            ),
            retrato=False,
        )

    arq = TAB / "tabela_stress_c4_vs_c5.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3.4 — Stress C4 vs C5 (bateria vs diesel puro)",
            legenda=(
                "O QUE MOSTRA: variacao do custo de C4 (diesel + FV) "
                "vs C5 (FV + BAT) sob diferentes valores de preco do "
                "diesel e CAPEX da bateria.\n"
                "COMO LER: identifica o ponto de cruzamento (breakeven) "
                "em cada eixo. Util para sensibilidade economica.\n"
                "CONCLUSAO: formato tabular complementar a Figura 3.3."
            ),
            retrato=False,
        )

    # === EXTENSOES DO LP: duais, sens param, breakeven, restricoes ativas ===

    # Figura 3.5 — Precos duais (shadow prices)
    pagina_imagem(
        pdf, FIG / "fig_precos_duais.png",
        "Figura 3.5 — Precos duais (shadow prices) das 9 classes de restricao",
        legenda=(
            "O QUE MOSTRA: o preco DUAL agregado de cada CLASSE de "
            "restricao no otimo da relaxacao LP do MILP, em R$ por "
            "unidade marginal de relaxacao. Sao 9 classes (R1 FV, R2 "
            "FV diurno, R3 EOL, R3hid HIDRO, R4 round-trip BAT, R6 "
            "balanco, R5 ciclos BAT, R7 Big-M dsl, R8 carga min dsl); "
            "duais sazonais (R1-R6) sao somados entre estacoes umida + "
            "seca. Extraido do solver HiGHS via res.ineqlin.marginals. "
            "Barras com hatch diagonal (//) = restricao ATIVA em pelo "
            "menos uma estacao.\n"
            "COMO LER: dual alto = restricao 'cara' (relaxar economiza "
            "muito); dual baixo = restricao com folga ou pouco impactante. "
            "R6 (balanco) tipicamente tem dual ~ c_ex global = custo "
            "marginal de atender 1 kWh adicional de demanda. R5 (ciclos "
            "da bateria) indica o valor de uma vida util maior. R3 com "
            "dual alto + x_EOL=0 confirma que a eolica esta forcada a "
            "0 (modo Rio Negro). R3hid com dual de 2,7-3,3 R$/kWh_HID "
            "indica que a hidrocinetica e BINDING no otimo do MILP "
            "sazonal nos cenarios A e C.\n"
            "CONCLUSAO: prova teorica da otimalidade. Permite responder a "
            "banca: 'quanto vale 1 kWh adicional de bateria?' = dual de "
            "R5 vezes o ciclos*DoD. Ou 'o que limita o sistema?' = "
            "restricao com maior dual."
        ),
    )

    # Figura 3.6 — Sensibilidade parametrica deterministica (4 figs)
    for nome_arq, label in [
        ("diesel", "preco do diesel"),
        ("capex_fv", "CAPEX FV"),
        ("capex_bat", "CAPEX bateria"),
        ("taxa_desconto", "taxa de desconto"),
    ]:
        pagina_imagem(
            pdf, FIG / f"fig_sensibilidade_param_{nome_arq}.png",
            f"Figura 3.6.{nome_arq} — Sensibilidade parametrica do LP — {label}",
            legenda=(
                f"O QUE MOSTRA: 3 paineis com a variacao do dimensionamento "
                f"otimo (FV*, BAT*) e do c_ex* em funcao de {label}, em "
                f"malha fina (11 pontos) e 1 parametro por vez. Linha "
                f"vertical pontilhada = valor baseline.\n"
                f"COMO LER: complementa a analise probabilistica (Monte "
                f"Carlo) com curvas determinisicas suaves. Inclinacao da "
                f"curva = sensibilidade local; mudanca brusca em FV*/BAT* "
                f"= ponto de switch entre regimes (ex.: bateria deixa de "
                f"valer a pena). Convergencia entre curvas dos 3 cenarios "
                f"= comportamento universal.\n"
                f"CONCLUSAO: para o caso 'preco diesel', a curva c_ex* "
                f"e PLANA (FV+BAT no otimo nao usa diesel — preco do "
                f"diesel e irrelevante para o c_ex). Para CAPEX_BAT e "
                f"taxa_desconto, c_ex tem inclinacao nao desprezivel — "
                f"sao os parametros mais importantes a refinar."
            ),
        )

    # Figura 3.7 — Break-even diesel
    pagina_imagem(
        pdf, FIG / "fig_breakeven_diesel.png",
        "Figura 3.7 — Break-even: preco do diesel onde Diesel-puro empata com FV+BAT",
        legenda=(
            "O QUE MOSTRA: curvas de custo anual de Diesel-puro (linhas "
            "solidas, quadrados) e FV+BAT-otimo (linhas tracejadas, "
            "circulos) em funcao do preco do diesel, para os 3 cenarios. "
            "Estrelas marcam pontos de cruzamento (break-even).\n"
            "COMO LER: abaixo do preco de break-even, Diesel-puro e mais "
            "barato; acima, FV+BAT compensa. Quando nao ha cruzamento na "
            "faixa, FV+BAT compensa em TODOS os precos testados — sistema "
            "robusto a flutuacao do preco do combustivel.\n"
            "CONCLUSAO: no Rio Negro, diesel custa R$11/L (frete fluvial). "
            "Mesmo se caisse a R$0,50/L, FV+BAT continuaria sendo melhor "
            "para os 3 cenarios — confirma a robustez do dimensionamento "
            "renovavel para flutuantes amazonicos."
        ),
    )

    # Figura 3.8 — Break-even CAPEX BAT
    pagina_imagem(
        pdf, FIG / "fig_breakeven_capex_bat.png",
        "Figura 3.8 — Break-even: CAPEX maximo da bateria para FV+BAT compensar",
        legenda=(
            "O QUE MOSTRA: custo anual de FV+BAT-otimo em funcao do CAPEX "
            "da bateria (200 a 8000 R$/kWh), comparado com o custo anual "
            "de Diesel-puro (linhas pontilhadas horizontais).\n"
            "COMO LER: para baixos CAPEX_BAT, FV+BAT e claramente mais "
            "barato. A medida que CAPEX_BAT aumenta, o LP automaticamente "
            "reduz x_BAT (e aumenta diesel ou FV direto). O break-even "
            "(estrela) seria o preco maximo aceitavel — se nao aparecer, "
            "FV+BAT-otimo eh sempre superior ao Diesel-puro (LP eh "
            "conservador: prefere FV-direto+BAT-zero a Diesel-puro).\n"
            "CONCLUSAO: para flutuantes amazonicos, o sistema FV+BAT e "
            "robusto ao CAPEX da bateria — mesmo precos 4x acima do "
            "atual de mercado nao invertem a decisao economica."
        ),
    )

    # Figura 3.MIX — Sweep de share renovavel (mistura forcada FV+BAT vs Diesel)
    pagina_imagem(
        pdf, FIG / "fig_sweep_share_renovavel.png",
        "Figura 3.MIX — Mistura forcada FV+BAT vs Diesel (sweep de share renovavel)",
        legenda=(
            "O QUE MOSTRA: 4 paineis com a varredura de mixes forcados "
            "FV+BAT vs Diesel (de 0% a 100% renovavel) para os 3 "
            "cenarios. Resolve um LP otimo SUJEITO a igualdade "
            "E_dsl = (1-share) * E_carga, ou seja: 'qual o melhor "
            "dimensionamento se eu obrigatoriamente quero X% diesel?'\n"
            "(1) c_ex vs share: mostra como o custo cai monotonicamente "
            "com mais renovavel. (2) FV* e BAT*: dimensionamento otimo "
            "para cada mix — note que a bateria so aparece a partir "
            "de ~70% renovavel (antes disso, FV+Diesel basta). (3) "
            "CAPEX: investimento necessario cresce com renovavel. (4) "
            "CO2: emissoes caem linearmente com share renovavel.\n"
            "COMO LER: as estrelas marcam o otimo livre do LP "
            "horario (sem restricao de mix nem R8b) — esta sempre em "
            "100% renovavel para os 3 cenarios do Rio Negro, porque "
            "o diesel a R$11/L e mais caro que a alternativa FV+BAT "
            "mesmo no break-even. Em v5 (Cap. 4) a R8b force "
            "share >= 87,5 % renovavel (12,5 % diesel) como margem "
            "de seguranca contra incerteza climatica.\n"
            "CONCLUSAO: responde objetivamente a pergunta 'qual a "
            "melhor porcentagem FV vs Diesel?' — economicamente puro "
            "e 100% FV+BAT; com seguranca v5 e 87,5% renovavel. "
            "Forcar 80%/20% custa ~80% mais que o otimo no "
            "Cenario A; forcar 50%/50% custa ~3x mais. A bateria so "
            "compensa para shares > 70% (abaixo disso, FV direto + "
            "diesel sem bateria e otimo)."
        ),
    )

    # Tabela 3.MIX — sweep_share_renovavel
    arq = TAB / "sweep_share_renovavel.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        # Renomeia colunas para legibilidade
        df_disp = df.copy()
        df_disp["share_pct"] = (df_disp["share_renov_target"] * 100).round(0)
        df_disp = df_disp[["cenario", "share_pct", "x_FV", "x_BAT",
                           "E_dsl_kWh", "c_ex", "CAPEX_R", "CO2_ton_ano",
                           "status"]]
        df_disp.columns = ["cenario", "share_renov_%", "FV_kWp",
                            "BAT_kWh", "E_dsl_kWh", "c_ex_R_kWh",
                            "CAPEX_R", "CO2_ton_ano", "status"]
        pagina_tabela(
            pdf, df_disp,
            titulo="Tabela 3.MIX — Sweep de mixes FV+BAT vs Diesel "
            "(11 pontos x 3 cenarios)",
            legenda=(
                "O QUE MOSTRA: para cada mix forcado entre FV+BAT e "
                "diesel (de 0%/100% a 100%/0%), o LP encontra o "
                "dimensionamento otimo (FV_kWp, BAT_kWh) que atende a "
                "demanda com EXATAMENTE essa proporcao energetica.\n"
                "COMO LER: linha por linha mostra (a) o tamanho otimo "
                "de cada componente (FV e BAT); (b) a energia anual "
                "que vem do diesel; (c) c_ex; (d) CAPEX; (e) emissoes "
                "CO2. Compare entre as linhas para ver o trade-off.\n"
                "CONCLUSAO: tabela de referencia para responder "
                "perguntas tipo 'e se eu so puder bancar 60% renovavel "
                "neste primeiro momento? Quanto FV preciso?' — leitura "
                "direta da tabela."
            ),
            retrato=False,
        )

    # Figura 3.9 — Restricoes ativas (heatmap)
    pagina_imagem(
        pdf, FIG / "fig_restricoes_ativas.png",
        "Figura 3.9 — Restricoes ATIVAS no otimo: heatmap de slacks",
        legenda=(
            "O QUE MOSTRA: matriz cenarios x restricoes colorida pelo "
            "slack normalizado (folga em %). Verde = restricao com folga "
            "(nao limita); Vermelho = restricao ATIVA (slack ~ 0, esta "
            "amarrada no limite e governa o otimo).\n"
            "COMO LER: celulas marcadas 'ATIVA' indicam onde o ponto otimo "
            "esta tocando a fronteira da restricao. Tipicamente R6 "
            "(atendimento da demanda) e R5 (ciclos da bateria) ficam "
            "ativas — significa que: (1) toda a demanda e atendida sem "
            "folga; (2) a capacidade da bateria esta limitada pelos ciclos "
            "anuais (250) e DoD (80%), nao pela energia.\n"
            "CONCLUSAO: identifica os 'gargalos' do sistema. Se a "
            "tecnologia da bateria evoluir (mais ciclos), R5 deixa de "
            "ser ativa e o sistema poderia reduzir x_BAT. Se a demanda "
            "crescer, R6 ainda governa. Util para roadmap de melhorias."
        ),
    )

    # === ANALISES PRATICAS DE ENGENHARIA ===

    # Figura 3.ES — Analise de escala
    pagina_imagem(
        pdf, FIG / "fig_analise_escala.png",
        "Figura 3.ES — Analise de escala: sizing otimo vs demanda anual",
        legenda=(
            "O QUE MOSTRA: 4 paineis em escala log-log com a evolucao "
            "do sistema otimo conforme a demanda anual cresce de "
            "1k a 60k kWh/ano. Exibe (1) FV* vs E_carga, (2) BAT* vs "
            "E_carga, (3) c_ex vs E_carga, (4) CAPEX total vs "
            "E_carga. Linhas tracejadas vermelhas = ajustes lineares "
            "no log-log (extracao de scaling laws E^alpha).\n"
            "COMO LER: inclinacao 1.0 no log-log indica escala linear "
            "(dobrar demanda dobra o equipamento). Tipicamente FV e "
            "BAT escalam linearmente (alpha ~ 1) acima do limiar de "
            "diluicao do CAPEX fixo do diesel. Abaixo desse limiar "
            "(~12k kWh/ano para Rio Negro), c_ex e penalizado pelo "
            "CAPEX fixo do diesel.\n"
            "CONCLUSAO: gera REGRAS DE BOLSO DE ENGENHARIA para "
            "extrapolar o dimensionamento a flutuantes de qualquer "
            "porte sem rerodar todo o LP. Identifica tambem o tamanho "
            "minimo viavel (~12k kWh/ano) abaixo do qual o investimento "
            "fica caro por kWh."
        ),
    )

    # Figura 3.2D — Heatmap 2D de sensibilidade
    pagina_imagem(
        pdf, FIG / "fig_sensibilidade_2d.png",
        "Figura 3.2D — Heatmap 2D de sensibilidade: c_ex vs (preco diesel x CAPEX BAT)",
        legenda=(
            "O QUE MOSTRA: para cada cenario (A, B, C), heatmap 8x8 "
            "do c_ex otimo no plano (CAPEX_BAT, preco_diesel). Verde "
            "= c_ex baixo (bom); vermelho = c_ex alto (ruim). "
            "Isolinhas pretas conectam pontos de iso-c_ex. Estrela "
            "azul = ponto operacional baseline (R$11/L diesel + R$1500/kWh BAT).\n"
            "COMO LER: complementa a Sensibilidade 1D (Fig 3.6) "
            "mostrando interacoes simultaneas entre 2 parametros. "
            "Regioes onde isolinhas sao paralelas e bem espacadas = "
            "alta sensibilidade do c_ex aquele parametro; regioes "
            "onde isolinhas se acumulam = ponto critico (transicao "
            "entre regimes). O baseline tipicamente fica em zona "
            "verde (c_ex bom) com folga ate ~50 % de mudanca em "
            "qualquer eixo.\n"
            "CONCLUSAO: identifica regioes de robustez do "
            "dimensionamento. Permite responder 'se o diesel subir "
            "20 % E a bateria cair 30 %, o sistema continua viavel?' "
            "olhando o pixel correspondente."
        ),
    )

    # Figura 3.OR — Orcamento limitado
    pagina_imagem(
        pdf, FIG / "fig_orcamento_limitado.png",
        "Figura 3.OR — Analise de orcamento limitado: sistema otimo sob restricao financeira",
        legenda=(
            "O QUE MOSTRA: 4 paineis com a resposta do LP ao "
            "adicionar restricao CAPEX_total <= B_max e varrer B_max. "
            "Mostra (1) c_ex vs orcamento, (2) FV* vs orcamento, "
            "(3) BAT* vs orcamento, (4) % do orcamento efetivamente "
            "usado.\n"
            "COMO LER: para orcamentos baixos, o LP e forcado a "
            "investir menos em FV+BAT e usar mais diesel — c_ex "
            "sobe. Para orcamentos generosos, o LP eventualmente "
            "atinge o otimo livre (saturacao) e o orcamento sobra. "
            "A diferenca entre 'orcamento usado' e 'B_max' indica "
            "folga financeira.\n"
            "CONCLUSAO: responde a pergunta pratica de stakeholders "
            "'quanto preciso bancar para ter o sistema otimo?' e "
            "'qual a melhor compra possivel se eu so tenho R$X?'. "
            "Util para apresentacao a financiadores e cooperativas."
        ),
    )

    # Figura 3.NT — Invariancia da ordem (nota tecnica)
    pagina_imagem(
        pdf, FIG / "fig_invariancia_ordem.png",
        "Figura 3.NT — NOTA TECNICA: invariancia da ordem das variaveis e restricoes",
        legenda=(
            "O QUE MOSTRA: prova empirica de que o LP retorna o "
            "MESMO otimo (custo, FV*, BAT*) sob 4 permutacoes "
            "diferentes da ordem das variaveis e das restricoes: "
            "(1) ordem original, (2) diesel-primeiro, (3) reversa "
            "total, (4) aleatoria. Em cada cenario A/B/C, as 4 "
            "barras sao identicas — confirma que a ordem e "
            "matematicamente irrelevante.\n"
            "POR QUE FAZER ESSA VERIFICACAO: porque a banca pode "
            "perguntar 'por que voce listou as variaveis nessa "
            "ordem? a escolha influencia o resultado?'. A resposta "
            "rigorosa e: nao influencia, porque o problema e "
            "convexo (LP linear) e portanto tem otimo unico. O "
            "solver HiGHS encontra esse otimo independentemente "
            "de como as variaveis estao numeradas.\n"
            "ATENCAO — escopo da invariancia: (a) Vale para o LP "
            "(matematica). (b) NAO vale para o despacho horario, "
            "que segue uma ORDEM DE MERITO ECONOMICO fixa: FV "
            "direto -> Bateria -> Diesel (do mais barato ao mais "
            "caro). Inverter essa ordem operacional seria "
            "fisicamente irracional (queimar diesel enquanto sol "
            "esta disponivel).\n"
            "CONCLUSAO: a robustez do dimensionamento otimo nao "
            "depende de convencoes de implementacao. Resposta "
            "rigorosa para a banca de defesa."
        ),
    )

    # Tabela 3.5 — Precos duais (tabela complementar)
    arq = TAB / "precos_duais.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3.5 — Precos duais (shadow prices) das 9 classes de restricao",
            legenda=(
                "O QUE MOSTRA: dual numerico de cada classe de "
                "restricao (R1, R2, R3, R3hid, R4, R5, R6, R7, R8) em "
                "cada cenario (A, B, C). Para as classes sazonais "
                "(R1-R6), o dual reportado e a soma dos duais umida + "
                "seca. Coluna 'unidade' indica em que unidades o dual e "
                "expresso (R$/kWh para R1-R5/R3hid, R$/kWh_demanda para "
                "R6, R$/kWh_diesel para R7/R8).\n"
                "COMO LER: dual = quanto o objetivo (custo anual) "
                "DIMINUIRIA se b_ub aumentasse 1 unidade. Para R1: "
                "quanto economizaria por kWh adicional de yield FV. "
                "Para R3hid: valor marginal de 1 kWh adicional de "
                "hidrocinetica (tipicamente 2,7-3,3 R$/kWh nos cenarios "
                "A e C). Para R6: custo marginal de servir 1 kWh "
                "adicional de demanda (= c_ex marginal). 'ativa=True' "
                "significa slack ~ 0 em pelo menos uma estacao.\n"
                "CONCLUSAO: dual de R6 ~ c_ex global, confirmando "
                "consistencia teorica. R3hid ativa indica que a "
                "hidrocinetica e binding no MILP sazonal."
            ),
            retrato=False,
        )

    # === NOTA TECNICA: LP horario 8760h + insight FV vs HID ===
    pagina_secao(
        pdf, "3.LP", "Nota tecnica — LP horario 8760h (gold standard) e insight FV vs HID",
        descricao=(
            "Em paralelo ao MILP sazonal de 17 variaveis (~50 ms), e "
            "implementado um LP horario 8760h com SoC dinamico hora-a-hora "
            "como GOLD STANDARD para validar o dimensionamento. Tem "
            "61.324 variaveis (4 capacidades + 7 vars/hora x 8760) e "
            "resolve em ~8s no HiGHS. Modela exatamente o acoplamento "
            "intra-dia entre FV+BAT (geracao diurna alimentando consumo "
            "noturno via bateria). Vai a fundo onde o MILP sazonal "
            "agrega: o sazonal usa fator de auto-consumo direto "
            "frac_hid_util para a hidrocinetica, mas isso NAO captura "
            "que a bateria pode armazenar excedente FV diurno para "
            "cobrir a noite — o LP horario SIM. Resultado: o MILP "
            "sazonal escolhe x_HID > 0 (~0,9 kW em A e C); o LP "
            "horario rejeita x_HID = 0 nos 3 cenarios. A conclusao "
            "qualitativa nos modelos SEM R8b (LP horario e MILP "
            "sazonal sem R9) e FV+BAT otimo, >99 % renovavel; quando "
            "aplicada a R8b (filosofia v5, Cap. 4), o motor diesel "
            "entra obrigatoriamente cobrindo 12,5 % da demanda e a "
            "fracao renovavel cai para ~87 %. Em ambos os casos a "
            "hidrocinetica permanece subotima."
        ),
        bullets=[
            "Insight central — custo por kWh GERADO (vida util "
            "anualizada / yield anual): FV custa R$ 0,30/kWh (CAPEX "
            "5 kR$/kWp / 1 712 kWh/kWp.ano); HIDROCINETICA custa "
            "R$ 0,94/kWh (CAPEX 28,75 kR$/kW efetivo / 3 757 kWh/kW.ano)",
            "Hidrocinetica e ~3x mais cara por kWh que o FV, MESMO "
            "gerando 24 h continuas. A vantagem fisica da geracao "
            "noturna nao supera a desvantagem economica do CAPEX "
            "elevado da turbina + ancoragem + logistica fluvial",
            "Custo de 1 kWh entregue a noite via FV + BAT (C_rate "
            "0,5): ~R$ 0,40-0,50/kWh (FV diurno barato + round-trip "
            "BAT). Custo via HIDROCINETICA noturna: R$ 0,94/kWh — "
            "FV+BAT vence",
            "Resultados MILP sazonal SEM R9 (fronteira teorica, "
            "alpha=0): Cen A 5,39 kWp + 5,05 kWh + 0,91 kW HID, CAPEX "
            "74,3 kR$, VPL R$ 666,7k (eq. C29); Cen B 1,58 kWp + 8,88 "
            "kWh + 0 HID, CAPEX 31,9 kR$, VPL R$ 348,7k (eq. C10); "
            "Cen C 3,96 kWp + 3,96 kWh + 0,88 kW HID, CAPEX 68,7 kR$, "
            "VPL R$ 585,0k (eq. C29)",
            "Resultados MILP sazonal COM R9 (alpha=12,5%, motor "
            "obrigatorio): Cen A 5,01 kWp + 0 BAT + 0,77 HID, CAPEX "
            "59,6 kR$, VPL R$ 396k (eq. C20); Cen B 1,27 kWp + 7,38 "
            "kWh, CAPEX 27,7 kR$, VPL R$ 247k (eq. C6); Cen C 3,60 "
            "kWp + 2,36 kWh + 0,60 HID, CAPEX 56,2 kR$, VPL R$ 392k "
            "(eq. C21)",
            "Resultados LP horario 8760h (gold standard, sem R8b): "
            "Cen A 8,38 kWp + 15,12 kWh + 0 HID; Cen B 1,72 kWp + "
            "6,54 kWh + 0 HID; Cen C 6,35 kWp + 12,76 kWh + 0 HID "
            "— mais FV, mais BAT, sem hidro",
            "Resultados MILP integrado v5 (Cap. 4, headline da defesa): "
            "Cen A 9,61 kWp + 15,30 kWh, CAPEX 82 kR$, LCOE 1,16 R$/kWh "
            "(eq. C6); Cen B 1,90 kWp + 8,34 kWh, CAPEX 27,3 kR$, LCOE "
            "3,90 R$/kWh (eq. C21); Cen C 6,98 kWp + 13,37 kWh, CAPEX "
            "67,8 kR$, LCOE 1,39 R$/kWh (eq. C21). Frac. renov. ~87,5% "
            "em todos (R8b ativa)",
            "Para a hidrocinetica empatar com FV+BAT no LP horario, "
            "CAPEX precisaria cair ~3x (de R$ 25 kR$/kW efetivo para "
            "~R$ 8 kR$/kW). Cenario possivel com escalonamento de "
            "producao serial ou subsidio fluvial regional",
        ],
    )

    # === POS-ANALISES (validam o otimo) ===
    pagina_secao(
        pdf, "3A", "Pos-analises de sensibilidade e validacao",
        descricao=(
            "Conjunto de analises que testam a robustez do otimo "
            "obtido pelo LP. Combina varredura deterministica (grid "
            "fatorial grosso e refinado), validacao cruzada entre "
            "metodos (comparativo x LP x grid), analises probabilisticas "
            "(Monte Carlo simples, estendido e com reotimizacao) e "
            "decomposicao de variancia por Sobol. Todas usam o mesmo "
            "modelo do Capitulo 2 mas variam parametros incertos "
            "(precos, meteorologia, demanda) ou exploram o entorno do "
            "otimo. O objetivo e responder: 'a recomendacao do "
            "Capitulo 3 sobrevive a variacao razoavel das hipoteses?'"
        ),
        bullets=[
            "grid_fatorial: varredura grossa em (x_FV, x_BAT, x_EOL)",
            "grid_refinado: varredura fina em torno do otimo",
            "cross_validate: triangulacao entre metodos de "
            "dimensionamento",
            "monte_carlo: tornado de Spearman (N=500)",
            "monte_carlo_estendido: meteorologia + demanda + "
            "economia",
            "monte_carlo_reotim: incerteza no proprio dimensionamento "
            "otimo (N=1000 reotimizacoes)",
            "sobol: indices S1 (efeito principal) e ST (efeito total) "
            "via SALib",
        ],
    )

    # Grid fatorial
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, GRID / f"fig_heatmap_cex_{cen}.png",
            f"Figura 3A.1.{cen} — Grid fatorial: heatmap de c_ex — Cenario {cen}",
            legenda=(
                "O QUE MOSTRA: heatmap 2D do c_ex (cor) em funcao do "
                "dimensionamento (kWp_FV no eixo x, kWh_BAT no eixo "
                "y) — varredura deterministica do espaco de "
                "dimensionamento.\n"
                "COMO LER: cores frias (azul) = c_ex baixo (otimo). "
                "Cores quentes (vermelho) = c_ex alto. O ponto otimo "
                "do LP deve coincidir com o pixel mais azul. A "
                "topologia mostra se o otimo e bem definido (vale "
                "estreito) ou difuso (planalto).\n"
                "CONCLUSAO: validacao visual do LP. Vale aberto "
                "indica robustez (pequenas mudancas no "
                "dimensionamento mantem c_ex baixo)."
            ),
        )
        pagina_imagem(
            pdf, GRID / f"fig_pareto_{cen}.png",
            f"Figura 3A.2.{cen} — Grid fatorial: fronteira de Pareto — Cenario {cen}",
            legenda=(
                "O QUE MOSTRA: fronteira de Pareto entre c_ex "
                "(eixo y, minimizar) e fracao renovavel (eixo x, "
                "maximizar) — todos os pontos do grid plotados.\n"
                "COMO LER: a fronteira (envoltoria inferior-direita) "
                "mostra o trade-off otimo. Pontos acima da fronteira "
                "sao dominados (existe outro melhor em ambos os "
                "criterios).\n"
                "CONCLUSAO: serve para selecionar configuracoes que "
                "balanceiam custo e sustentabilidade — nao basta "
                "minimizar c_ex se a fracao renovavel cai a zero."
            ),
        )
    pagina_imagem(
        pdf, GRID / "fig_sensibilidade_eolica.png",
        "Figura 3A.3 — Grid fatorial: sensibilidade a potencia eolica",
        legenda=(
            "O QUE MOSTRA: variacao do c_ex e da fracao renovavel "
            "ao variar a potencia eolica instalada (kW_EOL).\n"
            "COMO LER: em Manaus/Rio Negro, c_ex deve ser "
            "praticamente insensivel a kW_EOL — confirma que vento "
            "e fonte irrelevante (vento medio < 3 m/s).\n"
            "CONCLUSAO: justifica empiricamente a desativacao da "
            "eolica no modo Rio Negro."
        ),
    )

    # Grid refinado
    for cen in ("A", "B", "C"):
        pagina_imagem(
            pdf, GRIDR / f"fig_heatmap_refinado_{cen}.png",
            f"Figura 3A.4.{cen} — Grid refinado: heatmap em torno do otimo — Cenario {cen}",
            legenda=(
                "O QUE MOSTRA: zoom do heatmap 3A.1 com malha mais "
                "fina (passo 0,5 kWp x 1 kWh) ao redor do otimo do "
                "LP.\n"
                "COMO LER: confirma que o LP encontrou de fato o "
                "minimo (sem otimos locais escondidos no entorno).\n"
                "CONCLUSAO: validacao final do otimo pela vizinhanca "
                "imediata."
            ),
        )

    # Cross-validate
    pagina_imagem(
        pdf, CVAL / "fig_triangulacao_FV_BAT.png",
        "Figura 3A.5 — Cross-validate: triangulacao FV x BAT dos 3 metodos",
        legenda=(
            "O QUE MOSTRA: o (kWp_FV*, kWh_BAT*) otimo obtido por 3 "
            "metodos diferentes — varredura comparativa de C1-C15, "
            "grid fatorial, otimizacao LP — sobrepostos no mesmo "
            "plano.\n"
            "COMO LER: convergencia dos 3 pontos = robustez do "
            "otimo. Divergencia significaria erro num dos metodos.\n"
            "CONCLUSAO: triangulacao metodologica classica para "
            "validacao independente."
        ),
    )
    pagina_imagem(
        pdf, CVAL / "fig_cex_por_metodo.png",
        "Figura 3A.6 — Cross-validate: c_ex obtido por cada metodo",
        legenda=(
            "O QUE MOSTRA: c_ex final obtido por cada um dos 3 "
            "metodos.\n"
            "COMO LER: diferenca tipica < 2 % e considerada "
            "convergencia. Diferencas > 5 % apontam para "
            "inconsistencias entre as formulacoes.\n"
            "CONCLUSAO: validacao numerica complementar a 3A.5."
        ),
    )
    arq = CVAL / "triangulacao_resultados.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3A.1 — Triangulacao (LP x grid x refinado)",
            legenda=(
                "O QUE MOSTRA: convergencia numerica entre os "
                "metodos de dimensionamento. Colunas: metodo, "
                "kWp_FV, kWh_BAT, c_ex.\n"
                "COMO LER: linhas devem ser quase identicas dentro "
                "de cada cenario.\n"
                "CONCLUSAO: confirmacao quantitativa da Figura "
                "3A.5/3A.6."
            ),
            retrato=False,
        )

    # Monte Carlo
    pagina_imagem(
        pdf, MC / "fig_histograma_cex.png",
        "Figura 3A.7 — Monte Carlo: histograma de c_ex (N=500)",
        legenda=(
            "O QUE MOSTRA: distribuicao do c_ex obtida por 500 "
            "amostragens Latin Hypercube dos parametros incertos "
            "(preco diesel, CAPEX FV, CAPEX BAT, taxa de desconto, "
            "etc.).\n"
            "COMO LER: largura do histograma = incerteza propagada. "
            "Tipicamente assimetrico a direita (cauda longa para "
            "cenarios pessimistas).\n"
            "CONCLUSAO: substitui o valor pontual do c_ex (Capitulo "
            "2) por uma distribuicao — base para analises de risco."
        ),
    )
    pagina_imagem(
        pdf, MC / "fig_cdf_cex.png",
        "Figura 3A.8 — Monte Carlo: CDF de c_ex",
        legenda=(
            "O QUE MOSTRA: distribuicao acumulada (CDF) de c_ex.\n"
            "COMO LER: o eixo y e a probabilidade de o c_ex ser <= "
            "um certo valor. Permite extrair percentis: P5 (cenario "
            "otimista), P50 (mediana), P95 (pessimista).\n"
            "CONCLUSAO: P50 e a estimativa central; P95 e a 'pior "
            "razoavel' usada em decisoes conservadoras."
        ),
    )
    pagina_imagem(
        pdf, MC / "fig_convergencia.png",
        "Figura 3A.9 — Monte Carlo: curva de convergencia",
        legenda=(
            "O QUE MOSTRA: estimativa da media de c_ex em funcao do "
            "tamanho da amostra (N=1, 2, ..., 500).\n"
            "COMO LER: estabilizacao do valor a partir de certo N "
            "indica que mais amostras nao melhoram a estimativa "
            "significativamente.\n"
            "CONCLUSAO: justifica o N=500 escolhido — valores "
            "tipicos estabilizam em N>200."
        ),
    )
    pagina_imagem(
        pdf, MC / "fig_tornado.png",
        "Figura 3A.10 — Monte Carlo: tornado de Spearman",
        legenda=(
            "O QUE MOSTRA: ranking de parametros pelo coeficiente "
            "de correlacao rank de Spearman com c_ex. Barras "
            "horizontais ordenadas em forma de tornado.\n"
            "COMO LER: barra mais longa (no topo) = parametro de "
            "maior alavancagem. Sinal positivo = aumentar o "
            "parametro aumenta c_ex; sinal negativo = inverso.\n"
            "CONCLUSAO: orienta o foco de pesquisa de mercado: "
            "parametros do topo justificam levantamentos cuidadosos; "
            "parametros do fundo podem usar valores tabelados."
        ),
    )

    # MC estendido
    pagina_imagem(
        pdf, MCEXT / "fig_tornado_completo.png",
        "Figura 3A.11 — Monte Carlo estendido: tornado completo (incl. meteo + demanda)",
        legenda=(
            "O QUE MOSTRA: mesmo tornado da Fig. 3A.10 mas com "
            "parametros adicionais: meteorologia (GHI, T_amb), "
            "demanda (perfil horario, consumo anual).\n"
            "COMO LER: permite comparar a importancia de parametros "
            "economicos vs operacionais.\n"
            "CONCLUSAO: tipicamente mostra que economia (preco "
            "diesel, CAPEX) domina sobre meteorologia em climas "
            "estaveis como Manaus."
        ),
    )
    pagina_imagem(
        pdf, MCEXT / "fig_decomposicao_variancia.png",
        "Figura 3A.12 — Monte Carlo estendido: decomposicao da variancia",
        legenda=(
            "O QUE MOSTRA: pizza ou barra empilhada da fracao da "
            "variancia de c_ex explicada por cada grupo de "
            "parametros (economicos, meteorologicos, demanda).\n"
            "COMO LER: somar 100 % entre todas as fontes (modelo "
            "aditivo).\n"
            "CONCLUSAO: complementa o tornado mostrando "
            "contribuicao agregada por categoria."
        ),
    )
    pagina_imagem(
        pdf, MCEXT / "fig_histograma_comparativo.png",
        "Figura 3A.13 — Monte Carlo estendido: histogramas comparativos",
        legenda=(
            "O QUE MOSTRA: histogramas sobrepostos de c_ex sob "
            "diferentes hipoteses de incerteza: so economia, so "
            "meteorologia, tudo junto.\n"
            "COMO LER: a largura relativa indica qual fonte de "
            "incerteza domina.\n"
            "CONCLUSAO: util para comunicar 'de onde vem a "
            "incerteza'."
        ),
    )

    # MC com reotimizacao
    pagina_imagem(
        pdf, MCREOT / "fig_histogramas_dimensionamento.png",
        "Figura 3A.14 — Monte Carlo com reotimizacao: histograma do dimensionamento otimo",
        legenda=(
            "O QUE MOSTRA: distribuicao do (kWp_FV*, kWh_BAT*) "
            "otimo quando os parametros economicos sao reamostrados "
            "1000 vezes.\n"
            "COMO LER: largura dos histogramas = incerteza no "
            "proprio dimensionamento. Histogramas estreitos = "
            "decisao robusta.\n"
            "CONCLUSAO: responde 'meu dimensionamento mudaria muito "
            "se eu errasse o preco do diesel?'"
        ),
    )
    pagina_imagem(
        pdf, MCREOT / "fig_scatter_dimensionamento.png",
        "Figura 3A.15 — Monte Carlo com reotimizacao: scatter (FV, BAT)",
        legenda=(
            "O QUE MOSTRA: 1000 pontos no plano (kWp_FV, kWh_BAT) "
            "— cada ponto e o otimo de uma reamostragem.\n"
            "COMO LER: nuvem concentrada = otimo robusto. Nuvem "
            "dispersa = decisao sensivel as hipoteses.\n"
            "CONCLUSAO: visualizacao da regiao de robustez do "
            "dimensionamento."
        ),
    )
    pagina_imagem(
        pdf, MCREOT / "fig_banda_reotim_vs_fixo.png",
        "Figura 3A.16 — Monte Carlo com reotimizacao: banda comparativa (reotim vs fixo)",
        legenda=(
            "O QUE MOSTRA: banda de incerteza do c_ex sob duas "
            "estrategias: (a) reotimizar a cada novo conjunto de "
            "parametros e (b) manter o dimensionamento fixo do "
            "otimo nominal.\n"
            "COMO LER: a diferenca entre as bandas e o 'valor da "
            "flexibilidade' — quanto se ganha podendo redimensionar "
            "depois de saber os parametros reais.\n"
            "CONCLUSAO: pequena diferenca = dimensionamento robusto, "
            "vale a pena fixar; grande diferenca = vale a pena "
            "esperar para decidir."
        ),
    )

    # Sobol
    pagina_imagem(
        pdf, SOBOL / "fig_sobol_barras.png",
        "Figura 3A.17 — Sobol: indices S1 e ST por parametro e cenario",
        legenda=(
            "O QUE MOSTRA: indices de Sobol S1 (efeito principal) "
            "e ST (efeito total, incluindo interacoes) por "
            "parametro e por cenario, em barras agrupadas.\n"
            "COMO LER: S1 = fracao da variancia de c_ex explicada "
            "pelo parametro sozinho. ST = inclui o efeito do "
            "parametro mais interacoes com outros. Diferenca "
            "ST - S1 > 0 indica interacoes (modelo nao-aditivo).\n"
            "CONCLUSAO: parametros com S1 alto justificam "
            "levantamento cuidadoso. ST proximo de S1 indica que "
            "podemos analisar parametros isoladamente."
        ),
    )
    pagina_imagem(
        pdf, SOBOL / "fig_sobol_vs_spearman.png",
        "Figura 3A.18 — Sobol vs Spearman do Monte Carlo",
        legenda=(
            "O QUE MOSTRA: comparacao do ranking de importancia "
            "obtido por Sobol (variance-based) vs Spearman "
            "(correlation-based) para os mesmos parametros.\n"
            "COMO LER: rankings concordantes = importancia robusta "
            "(invariante ao metodo). Discordancias geralmente vem "
            "de relacoes nao-monotonicas (que Spearman nao "
            "captura).\n"
            "CONCLUSAO: triangulacao metodologica de analise de "
            "sensibilidade."
        ),
    )
    arq = SOBOL / "sobol_indices.csv"
    if arq.exists():
        df = pd.read_csv(arq)
        pagina_tabela(
            pdf, df,
            titulo="Tabela 3A.2 — Indices de Sobol (S1, ST)",
            legenda=(
                "O QUE MOSTRA: tabela completa dos indices S1 e ST "
                "com intervalos de confianca bootstrap (S1_conf, "
                "ST_conf), por parametro e por cenario.\n"
                "COMO LER: S1: variancia individual; ST: variancia "
                "total. soma(S1) ~ 1 indica modelo quase aditivo; "
                "soma(ST) > 1 indica interacoes substanciais. "
                "Confianca pequena (< 5 % do valor) indica "
                "convergencia.\n"
                "CONCLUSAO: a soma(S1) ~ 0,98 confirma "
                "linearidade — a abordagem aditiva do tornado e "
                "valida."
            ),
        )


# --------------------------------------------------------------------- #
# Orquestrador
# --------------------------------------------------------------------- #

# --------------------------------------------------------------------- #
# Capitulo 4 — MILP integrado (refinamento final v3)
# --------------------------------------------------------------------- #
def capitulo_integrado(pdf: PdfPages) -> None:
    """Capitulo sobre o MILP integrado refinado.

    Apresenta a formulacao unificada (capacidades + despacho + cenarios
    estocasticos S1-S4 + unit commitment + ENS), os 8 refinamentos
    aplicados na rodada final, e os resultados nos 3 cenarios A/B/C.
    """
    pagina_secao(
        pdf,
        numero="4",
        titulo="MILP integrado v5 (motor obrigatorio + combustivel minimo)",
        descricao=(
            "Formulacao MILP unificada que combina dimensionamento, "
            "despacho horario, cenarios climaticos estocasticos S1-S4, "
            "unit commitment do motor (u_dsl, start_dsl) e dinamica de "
            "SOC da bateria em um unico problema. Filosofia v5: motor "
            "diesel OBRIGATORIAMENTE instalado E usado (>=12,5% da "
            "demanda anual, restricao R8b), mas o solver decide QUANDO "
            "ligar (u_dsl e variavel de decisao). A funcao objetivo "
            "MINIMIZA o consumo de combustivel; CAPEX entra como "
            "desempate pequeno (epsilon=1e-4). Alternativa moderna ao "
            "MILP sazonal e ao LP horario 8760h (gold standard).\n\n"
            "POR QUE O DIESEL E OBRIGATORIO (R8b): o sistema flutuante "
            "isolado opera sob INCERTEZA ESTRUTURAL no Rio Negro - dias "
            "nublados consecutivos na chuvosa (FV gera <30% nominal por "
            "3-7 dias), seca extrema reduz vazao do rio e potencia "
            "hidrocinetica (out-nov), vento Manaus <3 m/s (eolica nula "
            ">70% do ano), falhas operacionais e picos extraordinarios "
            "de demanda. As 14 configs SEM diesel do catalogo (C17-C30) "
            "apresentam confiabilidade baixa (1,5-91%) nessas condicoes "
            "- o sistema 'economiza' deixando de atender a demanda. O "
            "diesel cobre essa incerteza como backup garantido. A "
            "margem de 12,5% e calibrada pelo gap entre o LP horario "
            "idealizado (~100% renovavel viavel sob condicoes ideais) "
            "e o despacho real com incertezas (~87,5%)."
        ),
        bullets=[
            "Cenarios climaticos S1-S4: cheia/nublado (S1), cheia/sol "
            "(S2), seca/nublado (S3), seca/sol (S4) - com probabilidades "
            "0.30/0.20/0.20/0.30.",
            "Yields FV/EOL/HID usam ModeloFotovoltaico, ModeloEolico e "
            "ModeloHidrocinetica (mesmos modelos do despacho horario), "
            "garantindo consistencia fisica.",
            "Perfil diario de carga calculado pela media das 8760 horas "
            "anuais (nao apenas 30 dias).",
            "Motor diesel OBRIGATORIO: instalado (DIESEL_OVERSIZE_FACTOR"
            "=1.0 x pico) e usado (R8b: E_dsl >= 12,5% da demanda anual). "
            "u_dsl[t,s] e variavel de decisao - solver liga ~1.000-1.500h"
            "/ano nas horas criticas (nao 8760h).",
            "Funcao objetivo: minimizar Sum(litros_combustivel) + "
            "epsilon*CAPEX. Combustivel domina; CAPEX so desempata.",
            "Renovaveis (FV/BAT/EOL/HID) operam como COMPLEMENTARES, "
            "atendendo ~87% da demanda. Confiabilidade emerge da "
            "combinacao: R8b (12,5% diesel) + cenarios criticos + "
            "ENS_PENALTY (100k R$/kWh).",
            "ParticipacaoFontes (pos-processamento): bateria nao e "
            "fonte primaria; descarga e redistribuida proporcionalmente "
            "as fontes que carregaram (solar/hidro/eolica/diesel).",
            "Eolica habilitada por padrao (permitir_eolica=True) - o "
            "solver decide se usa. Em Manaus o vento e baixo (~2-3 m/s "
            "vs cut-in 3 m/s), entao o solver zera naturalmente.",
            "Modo SENSIBILIDADE (motor_sempre_ligado=True): forca "
            "u_dsl=1 em todas as horas para analise comparativa. NAO e "
            "o modo padrao.",
            "Solucao otima: config_otima='OTIMO' (sentinela) + "
            "config_equivalente em C1-C30 (topologia real). NUNCA cria C31+.",
        ],
    )

    # --- Tabela com resultados do MILP integrado ---
    try:
        df_int = pd.read_csv(OUT / "tabelas/tabela_otimizacao_integrada.csv")
        cols_show = [
            "cenario_demanda", "config_otima", "config_equivalente",
            "config_equivalente_nome", "permitir_eolica",
            "FV_kWp", "BAT_kWh", "HID_kW", "DSL_kW",
            "diesel_instalado_bool", "diesel_usado_bool",
            "CAPEX_R", "LCOE_anual_R_kWh", "atendimento_pct",
            "fracao_renovavel_energia",
        ]
        cols_show = [c for c in cols_show if c in df_int.columns]
        pagina_tabela(
            pdf, df_int, "Resultado MILP integrado v5 - 3 cenarios A/B/C",
            colunas=cols_show, retrato=False,
            legenda=(
                "Capacidades otimas, configuracao equivalente, CAPEX, LCOE "
                "anual representativo e fracao renovavel da energia suprida. "
                "Filosofia v5: motor diesel instalado E usado (R8b: minimo "
                "12,5% da demanda); solver decide horas de operacao "
                "(~1.000-1.500h/ano). Fracao renovavel real ~87% reflete a "
                "complementaridade FV/BAT/EOL/HID, nao 100% renovavel. "
                "LCOE = LCOE_anual_R_kWh (anual representativo); para LCOE "
                "de 15 anos com degradacao e substituicoes, use o modulo "
                "progressao_linear."
            ),
        )
    except Exception as e:
        print(f"[pdf cap4] aviso: tabela_otimizacao_integrada.csv {e}")

    # --- Tabela de participacao das fontes (resumo por cenario) ---
    try:
        df_part = pd.read_csv(OUT / "tabelas/tabela_resumo_participacao_fontes.csv")
        pagina_tabela(
            pdf, df_part,
            "Participacao das fontes primarias (resumo por cenario de demanda)",
            retrato=False,
            legenda=(
                "Decomposicao por fonte primaria da energia suprida. A "
                "bateria nao e fonte primaria; sua descarga e redistribuida "
                "proporcionalmente as fontes que a carregaram. A coluna "
                "bateria_caminho_pct mostra a fracao da demanda que passou "
                "pela bateria (nao deve ser somada com solar/hidro/eolica/"
                "diesel, pois geraria dupla contagem)."
            ),
        )
    except Exception as e:
        print(f"[pdf cap4] aviso: tabela_resumo_participacao_fontes.csv {e}")

    # --- Tabela de participacao por cenario CLIMATICO (S1-S4) ---
    try:
        df_clim = pd.read_csv(
            OUT / "tabelas/tabela_participacao_fontes_por_cenario_climatico.csv"
        )
        # Filtra so colunas-chave para nao ficar gigante
        cols_clim = [
            "cenario_demanda", "cenario_climatico", "label_cenario_climatico",
            "probabilidade_cenario_climatico", "fonte",
            "total_primario_kWh", "total_primario_pct_demanda_atendida",
            "demanda_atendida_kWh", "ens_kWh",
        ]
        cols_clim = [c for c in cols_clim if c in df_clim.columns]
        pagina_tabela(
            pdf, df_clim,
            "Participacao das fontes por cenario climatico S1-S4",
            colunas=cols_clim, retrato=False,
            max_rows_per_page=24,
            legenda=(
                "Detalhe da participacao por (cenario_demanda x "
                "cenario_climatico x fonte). Permite observar como a "
                "solucao se comporta em cada combinacao climatica - por "
                "exemplo, em S3 (seca/nublado) a participacao de solar "
                "via bateria pode aumentar, enquanto S2 (cheia/sol) "
                "pode aumentar a participacao direta. O solver NAO "
                "escolhe o cenario climatico - todos os 4 sao "
                "considerados simultaneamente, ponderados pelas "
                "probabilidades."
            ),
        )
    except Exception as e:
        print(f"[pdf cap4] aviso: tabela_participacao_fontes_por_cenario_climatico.csv {e}")

    # --- Tabela comparativa dos otimizadores ---
    try:
        df_cmp = pd.read_csv(OUT / "tabelas/comparativo_otimizadores.csv")
        cols_cmp = [
            "cenario", "modelo", "descricao_modelo", "usa_R9",
            "alpha_incerteza", "permitir_eolica",
            "FV_kWp", "BAT_kWh", "HID_kW",
            "diesel_instalado_bool", "diesel_usado_bool",
            "energia_diesel_kWh", "CAPEX_R", "LCOE_R_kWh",
            "ENS_kWh", "atendimento_pct", "fracao_renovavel_energia",
            "config_equivalente",
        ]
        cols_cmp = [c for c in cols_cmp if c in df_cmp.columns]
        pagina_tabela(
            pdf, df_cmp,
            "Comparativo dos otimizadores (4 modelos lado a lado)",
            colunas=cols_cmp, retrato=False,
            legenda=(
                "Comparacao dos 4 modelos de otimizacao do projeto: "
                "(1) MILP sazonal sem R9 como fronteira teorica; "
                "(2) MILP sazonal com R9 (alpha=0.125) como modelo com "
                "backup mandatorio; "
                "(3) MILP integrado v5 (filosofia oficial do TCC: motor "
                "obrigatorio + combustivel minimo, cenarios S1-S4); "
                "(4) LP horario 8760h como gold standard. "
                "As colunas usa_R9, alpha_incerteza, descricao_modelo e "
                "permitir_eolica deixam explicito o regime de cada modelo. "
                "A configuracao equivalente C1-C30 e mapeada por topologia, "
                "considerando diesel INSTALADO E USADO no integrado v5."
            ),
        )
    except Exception as e:
        print(f"[pdf cap4] aviso: comparativo_otimizadores.csv {e}")



def main() -> None:
    # Aplica estilo do projeto quando disponivel
    try:
        from plot_style import aplicar_estilo
        aplicar_estilo()
    except Exception:
        pass

    OUT.mkdir(exist_ok=True)
    print(f"[pdf] gerando {PDF_PATH} ...")

    with PdfPages(PDF_PATH) as pdf:
        pagina_capa(pdf)
        capitulo_0d(pdf)
        capitulo_exergo(pdf)
        capitulo_otimizacao(pdf)
        capitulo_integrado(pdf)

        info = pdf.infodict()
        info["Title"] = "Relatorio consolidado — Metodologia TCC"
        info["Author"] = "Gabriel Queiroz"
        info["Subject"] = (
            "Modelagem 0D, exergoeconomia e otimizacao LP — sistema "
            "hibrido flutuante Rio Negro"
        )
        info["Keywords"] = (
            "motor 0D, Wiebe, Woschni, SPECO, exergia, LP, Sobol, "
            "Monte Carlo, Rio Negro, Manaus"
        )

    tam_kb = PDF_PATH.stat().st_size / 1024
    print(f"[pdf] OK: {PDF_PATH} ({tam_kb:.0f} KB)")


if __name__ == "__main__":
    main()
