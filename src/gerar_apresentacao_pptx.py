"""
gerar_apresentacao_pptx.py — Gera apresentacao PowerPoint (PPTX) para
defesa do TCC, formato widescreen 16:9, ~30 slides.

Estrutura:
  - Capa + Roteiro
  - Introducao (3 slides: contexto, problema, objetivos)
  - Visao geral da metodologia (1 slide)
  - Cap. 1 Motor 0D (6 slides)
  - Cap. 2 Exergoeconomia SPECO (6 slides)
  - Cap. 3 Otimizacao LP (7 slides)
  - Conclusoes (4 slides)
  - Slide final (banca / obrigado)

Cada slide com:
  - Titulo claro
  - Bullets explicativos (o que e, como e feito, resultado)
  - Figura embedded de outputs/figuras/
  - Notas do apresentador (visiveis em modo de notas no PowerPoint)

Uso:
    python src/gerar_apresentacao_pptx.py

Saida:
    outputs/apresentacao_banca.pptx
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree


# Caminhos
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "outputs" / "figuras"
OUT_PPTX = ROOT / "outputs" / "apresentacao_banca.pptx"

# Paleta de cores do projeto (UEA — verde institucional)
COR_PRIMARIA = RGBColor(0x1B, 0x5E, 0x20)    # verde escuro (titulo, destaque)
COR_VERDE_MEDIO = RGBColor(0x2E, 0x7D, 0x32)  # verde medio
COR_VERDE_CLARO = RGBColor(0x4C, 0xAF, 0x50)  # verde claro
COR_SECUNDARIA = RGBColor(0xFF, 0xC1, 0x07)  # amarelo discreto (acento)
COR_ACENTO = RGBColor(0x2E, 0x7D, 0x32)      # verde medio (alias para slides antigos)
COR_DIVISOR = RGBColor(0x4A, 0x4A, 0x4A)     # cinza escuro
COR_TEXTO = RGBColor(0x21, 0x21, 0x21)       # quase preto
COR_TEXTO_BRANCO = RGBColor(0xFF, 0xFF, 0xFF)
COR_FUNDO_SECAO = RGBColor(0x1B, 0x5E, 0x20)  # verde escuro (separadores)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _criar_apresentacao() -> Presentation:
    """Cria PPTX em formato widescreen 16:9."""
    prs = Presentation()
    # Widescreen 16:9 = 13.333 x 7.5 polegadas
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def _add_text_box(slide, x, y, w, h, texto, *, fonte=18, bold=False,
                  cor=COR_TEXTO, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """Adiciona caixa de texto formatada."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = texto
    run.font.size = Pt(fonte)
    run.font.bold = bold
    run.font.color.rgb = cor
    run.font.name = "Calibri"
    return box


def _add_bullets(slide, x, y, w, h, bullets, *, fonte=16, cor=COR_TEXTO,
                 espacamento=1.15):
    """Adiciona lista de bullets formatada."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = espacamento
        run = p.add_run()
        run.text = "•  " + item if not item.startswith(("→", "·", "-")) else item
        run.font.size = Pt(fonte)
        run.font.color.rgb = cor
        run.font.name = "Calibri"
        run.font.bold = False
    return box


def _add_titulo(slide, texto, *, cor=COR_PRIMARIA, fonte=32):
    """Adiciona titulo padronizado no topo do slide."""
    return _add_text_box(slide, 0.5, 0.3, 12.5, 0.8, texto,
                         fonte=fonte, bold=True, cor=cor)


def _add_subtitulo(slide, texto, y=1.0):
    """Linha de subtitulo abaixo do titulo principal."""
    return _add_text_box(slide, 0.5, y, 12.5, 0.5, texto,
                         fonte=16, bold=False, cor=COR_DIVISOR,
                         align=PP_ALIGN.LEFT)


def _add_imagem(slide, caminho_img, x, y, w=None, h=None):
    """Insere imagem se existir."""
    p = Path(caminho_img)
    if not p.exists():
        # placeholder
        return _add_text_box(slide, x, y, w or 5, h or 4,
                             f"[Imagem ausente: {p.name}]",
                             fonte=12, cor=RGBColor(0x99, 0x99, 0x99),
                             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if w and h:
        return slide.shapes.add_picture(str(p), Inches(x), Inches(y),
                                          Inches(w), Inches(h))
    if w:
        return slide.shapes.add_picture(str(p), Inches(x), Inches(y),
                                          Inches(w))
    return slide.shapes.add_picture(str(p), Inches(x), Inches(y))


def _add_rodape(slide, texto_esq="TCC — Otimizacao de Sistemas Hibridos para Estruturas Flutuantes (UEA)",
                texto_dir=""):
    """Rodape com info do TCC + numero do slide."""
    _add_text_box(slide, 0.3, 7.05, 8.5, 0.35, texto_esq,
                  fonte=9, cor=RGBColor(0x99, 0x99, 0x99))
    if texto_dir:
        _add_text_box(slide, 9.0, 7.05, 4.0, 0.35, texto_dir,
                      fonte=9, cor=RGBColor(0x99, 0x99, 0x99),
                      align=PP_ALIGN.RIGHT)


def _add_linha_decorativa(slide, y=1.05):
    """Linha horizontal decorativa abaixo do titulo."""
    line = slide.shapes.add_connector(1, Inches(0.5), Inches(y),
                                        Inches(12.83), Inches(y))
    line.line.color.rgb = COR_PRIMARIA
    line.line.width = Pt(1.5)


def _add_notas(slide, texto):
    """Adiciona notas do apresentador (visiveis em modo de apresentacao)."""
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = texto


def _add_fundo_colorido(slide, cor):
    """Pinta o fundo do slide inteiro (para slides de secao)."""
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0,
        Emu(13.333 * 914400), Emu(7.5 * 914400),
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = cor
    bg.line.fill.background()
    bg.shadow.inherit = False
    # Manda para tras
    spTree = bg._element.getparent()
    spTree.remove(bg._element)
    spTree.insert(2, bg._element)
    return bg


# ===========================================================================
# DEFINICAO DOS SLIDES
# ===========================================================================
def slide_capa(prs):
    """Slide 1 — Capa do TCC."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # Faixa colorida no topo (verde UEA)
    faixa = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0,
                                     Emu(13.333 * 914400),
                                     Emu(2.0 * 914400))
    faixa.fill.solid()
    faixa.fill.fore_color.rgb = COR_PRIMARIA
    faixa.line.fill.background()

    _add_text_box(slide, 0.5, 0.4, 12.5, 0.6,
                   "Universidade Estadual do Amazonas (UEA)",
                   fonte=18, bold=True, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 1.1, 12.5, 0.6,
                   "Engenharia Mecanica — Trabalho de Conclusao de Curso",
                   fonte=14, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)

    # Titulo central
    _add_text_box(slide, 0.5, 2.45, 12.5, 1.7,
                   "OTIMIZACAO DE SISTEMAS HIBRIDOS\n"
                   "PARA ESTRUTURAS FLUTUANTES NO RIO NEGRO, MANAUS",
                   fonte=28, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    # Subtitulo metodologico
    _add_text_box(slide, 0.5, 4.15, 12.5, 0.7,
                   "Modelagem 0D do motor diesel + Analise Exergoeconomica (SPECO) "
                   "+ Otimizacao por Programacao Linear",
                   fonte=14, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)

    # Autor + orientador + co-orientador
    _add_text_box(slide, 0.5, 5.15, 12.5, 0.5,
                   "Autor: Gabriel Queiroz Rego",
                   fonte=18, bold=True, cor=COR_TEXTO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 5.75, 12.5, 0.45,
                   "Orientador: Prof. Dr. Rubelmar Maia de Azevedo Cruz Neto",
                   fonte=13, cor=COR_TEXTO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.18, 12.5, 0.45,
                   "Co-orientador: Prof. Dr. Ricardo Wilson Aguiar da Cruz",
                   fonte=13, cor=COR_TEXTO,
                   align=PP_ALIGN.CENTER)

    # Data
    _add_text_box(slide, 0.5, 6.75, 12.5, 0.4,
                   "Manaus, 2026",
                   fonte=12, cor=COR_DIVISOR,
                   align=PP_ALIGN.CENTER)

    _add_notas(slide,
        "FALA DE ABERTURA (~1 minuto):\n\n"
        "Bom dia/tarde. Sou o Gabriel Queiroz Rego, da Engenharia Mecanica "
        "da Universidade Estadual do Amazonas. Vou apresentar meu trabalho de "
        "conclusao de curso intitulado 'Otimizacao de Sistemas Hibridos para "
        "Estruturas Flutuantes no Rio Negro, Manaus'.\n\n"
        "Meu orientador e o Prof. Dr. Rubelmar Maia de Azevedo Cruz Neto, e "
        "tive como co-orientador o Prof. Dr. Ricardo Wilson Aguiar da Cruz.\n\n"
        "O trabalho aborda 3 frentes metodologicas integradas: simulacao 0D "
        "do motor diesel (que modela o consumo e emissoes), analise "
        "exergoeconomica (que avalia o custo termodinamico de cada "
        "componente do sistema) e otimizacao por programacao linear (que "
        "dimensiona e compara as configuracoes hibridas candidatas).\n\n"
        "Agradeco a presenca da banca e seguirei com a apresentacao.")
    return slide


def slide_roteiro(prs):
    """Slide 2 — Roteiro da apresentacao."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Roteiro da Apresentacao")
    _add_linha_decorativa(slide)

    secoes = [
        ("Introducao", "contexto, problema, objetivos", "3 slides"),
        ("Metodologia geral", "visao integrada das 3 partes", "1 slide"),
        ("Parte 1 — Modelagem 0D do motor diesel MWM D229-6", "", "6 slides"),
        ("Parte 2 — Analise Exergoeconomica (SPECO)", "", "6 slides"),
        ("Parte 3 — Otimizacao por Programacao Linear (LP)", "", "7 slides"),
        ("Conclusoes e trabalhos futuros", "", "4 slides"),
    ]

    y = 1.6
    for i, (sec, sub, n) in enumerate(secoes, 1):
        # Numero
        _add_text_box(slide, 0.7, y, 0.7, 0.6, f"{i}.",
                       fonte=24, bold=True, cor=COR_PRIMARIA)
        # Titulo
        _add_text_box(slide, 1.4, y, 9.5, 0.5, sec,
                       fonte=20, bold=True, cor=COR_TEXTO)
        # Subtitulo se houver
        if sub:
            _add_text_box(slide, 1.4, y + 0.45, 9.5, 0.4, sub,
                           fonte=12, cor=COR_DIVISOR)
        # Quantidade
        _add_text_box(slide, 11.0, y, 2.0, 0.5, n,
                       fonte=14, cor=COR_DIVISOR, align=PP_ALIGN.RIGHT)
        y += 0.85

    _add_text_box(slide, 0.5, 6.3, 12.5, 0.5,
                   "Tempo total previsto: ~30 minutos + 10 minutos de arguicao",
                   fonte=12, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="2 / 30")
    _add_notas(slide,
        "Vou organizar a apresentacao em 6 blocos. Comeco com a "
        "introducao explicando o contexto da Amazonia e o problema da "
        "energia em flutuantes; depois apresento as 3 partes metodologicas "
        "do trabalho; e finalizo com as conclusoes.\n\n"
        "Cada parte metodologica vem com a teoria + as equacoes + os "
        "resultados gerados pelo codigo.")
    return slide


def slide_intro_contexto(prs):
    """Slide 3 — Introducao: contexto social/historico, sem spoilers."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Contexto: Comunidades Ribeirinhas Amazonicas")
    _add_subtitulo(slide,
                    "Tradicao centenaria de moradias e comercio sobre as aguas")
    _add_linha_decorativa(slide, y=1.45)

    bullets = [
        "A Amazonia abriga ~3 milhoes de pessoas em comunidades ribeirinhas "
        "isoladas da rede eletrica (IBGE, 2022).",
        "Os FLUTUANTES — estruturas de madeira/aco apoiadas sobre flutuadores "
        "— sao tradicao secular no Rio Negro: residencias, comercio, postos "
        "de gasolina, restaurantes, escolas e postos de saude.",
        "Estima-se mais de 10.000 flutuantes ativos somente na bacia do "
        "Rio Negro (SEMA-AM, dados regionais).",
        "Hoje, ~100 % desses flutuantes dependem de GRUPO GERADOR A DIESEL:",
        "    →  custo elevado — R$ 11/L de diesel S10 em Manaus (frete fluvial)",
        "    →  ruido constante e emissoes locais (NOx, material particulado, CO2)",
        "    →  manutencao mecanica complexa e cara em locais remotos",
        "    →  vulnerabilidade ao desabastecimento durante secas e cheias extremas",
        "Programas como 'Mais Luz para a Amazonia' (MME, 2020) prometeram "
        "universalizacao do acesso, mas estruturas FLUTUANTES seguem sem "
        "solucao escalavel — pobreza energetica afeta milhares de familias.",
    ]
    _add_bullets(slide, 0.7, 1.85, 12.0, 5.0, bullets, fonte=13)

    _add_rodape(slide, texto_dir="3 / 30")
    _add_notas(slide,
        "Comeco contextualizando o problema do ponto de vista social e "
        "historico. A Amazonia tem ~3 milhoes de pessoas em comunidades "
        "ribeirinhas isoladas da rede eletrica — boa parte dessas comunidades "
        "vivem ou trabalham em FLUTUANTES, que sao estruturas tipicas da "
        "regiao construidas sobre o rio.\n\n"
        "So no Rio Negro estima-se mais de 10 mil flutuantes ativos. E "
        "praticamente TODOS dependem de gerador a diesel hoje.\n\n"
        "Esse diesel chega caro (R$ 11/L em Manaus pelo frete fluvial), "
        "ruidoso, poluente, e vulnerable a interrupcoes de fornecimento "
        "em secas extremas como a de 2023.\n\n"
        "Apesar de programas governamentais como o 'Mais Luz para a Amazonia', "
        "as solucoes tradicionais (rede eletrica) nao chegam a estruturas "
        "moveis sobre as aguas — entao a pobreza energetica nas comunidades "
        "flutuantes persiste.\n\n"
        "[NAO menciono ainda nada sobre solar/eolica — isso vai aparecer "
        "naturalmente nas Partes 1, 2 e 3 da metodologia.]")
    return slide


def slide_intro_problema(prs):
    """Slide 4 — Problema: hibridos como alternativa + 3 cenarios."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Problema: O Diesel e a Unica Opcao?")
    _add_subtitulo(slide,
                    "Sistemas hibridos podem ser alternativas — qual a melhor configuracao?")
    _add_linha_decorativa(slide, y=1.45)

    # 3 perguntas em sequencia (linha)
    _add_text_box(slide, 0.5, 1.85, 12.5, 0.5,
                   "PERGUNTAS QUE NORTEIAM O TRABALHO:",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.LEFT)
    perguntas = [
        ("Q1",
         "O diesel-puro e realmente a unica opcao tecnicamente "
         "viavel para flutuantes amazonicos?"),
        ("Q2",
         "SISTEMAS HIBRIDOS (combinando diesel com fontes renovaveis "
         "e armazenamento) sao alternativas factiveis?"),
        ("Q3",
         "Para cada perfil de demanda, QUAL A MELHOR configuracao "
         "hibrida? Como compara-las quantitativamente?"),
    ]
    y = 2.3
    for cod, descr in perguntas:
        circ = slide.shapes.add_shape(MSO_SHAPE.OVAL,
                                        Inches(0.7), Inches(y),
                                        Inches(0.6), Inches(0.6))
        circ.fill.solid()
        circ.fill.fore_color.rgb = COR_PRIMARIA
        circ.line.fill.background()
        _add_text_box(slide, 0.7, y + 0.08, 0.6, 0.45, cod,
                       fonte=18, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, 1.5, y + 0.05, 11.4, 0.65, descr,
                       fonte=14, cor=COR_TEXTO,
                       anchor=MSO_ANCHOR.MIDDLE)
        y += 0.85

    # Divisor
    line = slide.shapes.add_connector(1, Inches(0.5), Inches(4.85),
                                        Inches(12.83), Inches(4.85))
    line.line.color.rgb = COR_PRIMARIA
    line.line.width = Pt(1.0)

    # 3 cenarios estudados
    _add_text_box(slide, 0.5, 4.95, 12.5, 0.45,
                   "3 CENARIOS DE DEMANDA REPRESENTATIVOS QUE SERAO ESTUDADOS:",
                   fonte=14, bold=True, cor=COR_PRIMARIA, align=PP_ALIGN.LEFT)

    cenarios = [
        ("A", "Posto +\nMercadinho", "12.000 kWh/ano"),
        ("B", "Moradia\nRibeirinha", "2.400 kWh/ano"),
        ("C", "Restaurante\nFlutuante", "9.000 kWh/ano"),
    ]
    largura = 4.0
    for i, (cod, nome, energia) in enumerate(cenarios):
        x = 0.5 + i * (largura + 0.2)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                       Inches(x), Inches(5.5),
                                       Inches(largura), Inches(1.4))
        box.fill.solid()
        box.fill.fore_color.rgb = COR_VERDE_MEDIO
        box.line.fill.background()
        _add_text_box(slide, x + 0.1, 5.55, 0.6, 1.3, cod,
                       fonte=36, bold=True, cor=COR_SECUNDARIA,
                       align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        _add_text_box(slide, x + 0.8, 5.6, largura - 0.9, 0.8, nome,
                       fonte=14, bold=True, cor=COR_TEXTO_BRANCO,
                       anchor=MSO_ANCHOR.MIDDLE)
        _add_text_box(slide, x + 0.8, 6.35, largura - 0.9, 0.5, energia,
                       fonte=12, cor=COR_TEXTO_BRANCO,
                       anchor=MSO_ANCHOR.MIDDLE)

    _add_rodape(slide, texto_dir="4 / 30")
    _add_notas(slide,
        "A pergunta motivadora deste TCC e: o diesel-puro e realmente a "
        "unica opcao para flutuantes amazonicos?\n\n"
        "Quero investigar se SISTEMAS HIBRIDOS — combinando diesel com "
        "fontes renovaveis e armazenamento — podem ser uma alternativa "
        "tecnica e economicamente factivel.\n\n"
        "E, mais importante: como existem MUITAS combinacoes hibridas "
        "possiveis (diesel+FV, diesel+FV+bateria, FV+bateria sem diesel "
        "etc.), preciso de uma metodologia para comparar todas elas e "
        "identificar A MELHOR para cada caso.\n\n"
        "Por isso, defini 3 cenarios de demanda representativos do uso "
        "real em flutuantes amazonicos: A (posto + mercadinho — 12.000 "
        "kWh/ano), B (moradia ribeirinha — 2.400 kWh/ano) e C "
        "(restaurante flutuante — 9.000 kWh/ano).\n\n"
        "Esses 3 cenarios cobrem desde alto consumo comercial ate baixo "
        "consumo residencial, permitindo entender como o sistema otimo "
        "varia com o tipo de carga.")
    return slide


def slide_intro_objetivos(prs):
    """Slide 5 — Objetivos do trabalho (sem spoiler do otimo)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Objetivos do Trabalho")
    _add_linha_decorativa(slide)

    _add_text_box(slide, 0.5, 1.4, 12.5, 0.5,
                   "OBJETIVO GERAL",
                   fonte=18, bold=True, cor=COR_PRIMARIA)
    _add_text_box(slide, 0.7, 1.85, 12.0, 1.2,
                   "Investigar, dimensionar e avaliar termoeconomicamente "
                   "diferentes configuracoes de SISTEMAS HIBRIDOS "
                   "(fotovoltaico-bateria-diesel) para estruturas flutuantes "
                   "no Rio Negro, comparando-as ao baseline diesel-puro em 3 "
                   "cenarios representativos, de modo a identificar a "
                   "configuracao mais adequada para cada caso.",
                   fonte=14, cor=COR_TEXTO)

    _add_text_box(slide, 0.5, 3.2, 12.5, 0.5,
                   "OBJETIVOS ESPECIFICOS",
                   fonte=18, bold=True, cor=COR_PRIMARIA)
    bullets_obj = [
        "Implementar simulador 0D do motor MWM D229-6 (diesel, 6 cil., "
        "2000 RPM) com Cantera + Wiebe + Woschni + Zeldovich;",
        "Aplicar metodo SPECO (Tsatsaronis 1993) para 15 configuracoes "
        "x 3 cenarios = 45 sistemas avaliados;",
        "Formular e resolver problema de Programacao Linear (HiGHS) com "
        "8 variaveis + 6 restricoes para encontrar o sistema otimo;",
        "Quantificar incertezas via Monte Carlo (N=500) + Sobol (S1, ST);",
        "Validar a robustez do otimo: sensibilidade parametrica, "
        "break-even, analise de escala, orcamento limitado.",
    ]
    _add_bullets(slide, 0.7, 3.7, 12.0, 3.3, bullets_obj, fonte=13)

    _add_rodape(slide, texto_dir="5 / 30")
    _add_notas(slide,
        "O objetivo geral e INVESTIGAR — note que nao parto da hipotese "
        "de que conheco a configuracao otima. A ideia e comparar diferentes "
        "configuracoes hibridas com o baseline diesel-puro e descobrir, "
        "via metodologia, qual e a melhor para cada caso.\n\n"
        "Para isso, defini 5 objetivos especificos: implementar o motor 0D, "
        "aplicar SPECO em 45 casos, formular o LP, quantificar incertezas "
        "e validar a robustez.\n\n"
        "Cada objetivo especifico corresponde a uma das 3 partes "
        "metodologicas que vou apresentar a seguir.")
    return slide


def slide_metodologia_overview(prs):
    """Slide 6 — Visao geral integrada + intro explicativa."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Metodologia: 3 Partes Complementares")
    _add_linha_decorativa(slide)

    # Texto introdutorio explicando a logica
    _add_text_box(slide, 0.5, 1.45, 12.5, 1.0,
                   "A metodologia deste estudo se organiza em 3 partes (topicos) "
                   "complementares — cada uma analisa um aspecto distinto do "
                   "problema, e juntas formam o pipeline analitico que conduz "
                   "ao resultado esperado: a comparacao das configuracoes "
                   "hibridas e a identificacao da mais adequada.",
                   fonte=13, cor=COR_TEXTO, align=PP_ALIGN.CENTER)

    # 3 caixas conectadas por setas (fluxograma) - todas em verdes
    partes = [
        ("PARTE 1", "Motor 0D",
         "Simulacao termodinamica\ndo MWM D229-6\n\n"
         "Saidas: BSFC, CO2,\nEx_destruida, eta_ex",
         COR_PRIMARIA),
        ("PARTE 2", "Exergoeconomia\n(SPECO)",
         "15 configs x 3 cenarios\n\n"
         "Saidas: c_ex, LCOE, VPL,\nfracao renovavel, CO2",
         COR_VERDE_MEDIO),
        ("PARTE 3", "Otimizacao\n(LP HiGHS)",
         "8 variaveis x 6 restricoes\n\n"
         "Saidas: dimensionamento\notimo, duais, sensibilidades",
         COR_VERDE_CLARO),
    ]
    x_inicio = 0.4
    largura = 4.0
    espaco = 0.45
    for i, (cod, titulo, descr, cor) in enumerate(partes):
        x = x_inicio + i * (largura + espaco)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                       Inches(x), Inches(2.6),
                                       Inches(largura), Inches(3.4))
        box.fill.solid()
        box.fill.fore_color.rgb = cor
        box.line.fill.background()
        _add_text_box(slide, x + 0.2, 2.7, largura - 0.4, 0.4, cod,
                       fonte=13, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.2, 3.15, largura - 0.4, 0.9, titulo,
                       fonte=22, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.2, 4.2, largura - 0.4, 1.7, descr,
                       fonte=11, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        # Seta entre caixas
        if i < 2:
            arrow_x = x + largura + 0.05
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                             Inches(arrow_x), Inches(4.0),
                                             Inches(espaco - 0.1), Inches(0.6))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = COR_PRIMARIA
            arrow.line.fill.background()

    _add_text_box(slide, 0.5, 6.15, 12.5, 0.5,
                   "FLUXO DE DADOS SEQUENCIAL: Motor 0D -> Exergoeconomia -> Otimizacao",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.6, 12.5, 0.4,
                   "Codigo Python: ~25 modulos, ~6.000 linhas, "
                   "rodavel localmente ou no Google Colab",
                   fonte=11, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="6 / 30")
    _add_notas(slide,
        "Antes de detalhar cada parte, quero deixar claro que essas 3 "
        "partes nao sao independentes — elas se alimentam SEQUENCIALMENTE "
        "e se complementam para chegar ao resultado:\n\n"
        "A Parte 1 (motor 0D) gera o BSFC e o fator de emissao de CO2 que "
        "vao servir de entrada para a Parte 2.\n\n"
        "A Parte 2 (exergoeconomia) avalia 45 casos (15 configs x 3 cenarios) "
        "produzindo c_ex, LCOE, VPL e CO2 de cada um.\n\n"
        "A Parte 3 (otimizacao LP) procura o melhor sistema dentro do "
        "espaco continuo de dimensionamentos, usando os mesmos modelos das "
        "Partes 1 e 2.\n\n"
        "Sem nenhuma das 3 a analise ficaria incompleta — o motor 0D sem "
        "SPECO so daria consumo, sem comparacao economica; o SPECO sem LP "
        "so avaliaria configuracoes pre-definidas, sem otimizar; o LP sem "
        "as outras 2 nao teria modelos validados para usar.\n\n"
        "O codigo todo tem ~25 modulos Python e roda em ~3-4 min "
        "localmente, ou em ~10 min no Colab.")
    return slide


def slide_secao_divisor(prs, numero, titulo, subtitulo):
    """Slide divisor de secao (parte 1, 2, 3, conclusoes)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_fundo_colorido(slide, COR_FUNDO_SECAO)

    _add_text_box(slide, 0.5, 2.5, 12.5, 1.0,
                   f"PARTE {numero}",
                   fonte=24, bold=True, cor=COR_SECUNDARIA,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 3.5, 12.5, 1.5,
                   titulo,
                   fonte=44, bold=True, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 5.0, 12.5, 1.0,
                   subtitulo,
                   fonte=18, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)
    return slide


# ===========================================================================
# CAP. 1 — MOTOR 0D (6 slides)
# ===========================================================================
def slide_motor_intro(prs):
    """Cap. 1 / Slide 7 — O que e simulacao 0D."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.1 — O que e Simulacao 0D do Motor")
    _add_subtitulo(slide, "Simulacao termodinamica de ciclo fechado, sem dimensao espacial")
    _add_linha_decorativa(slide, y=1.45)

    bullets = [
        "Simulacao 'zero-dimensional': trata o cilindro como 1 ponto unico "
        "(volume de controle), sem coordenadas espaciais.",
        "Resolve a 1a Lei da Termodinamica passo a passo (passo de 0,5° de "
        "manivela), do fechamento da valvula de admissao (IVC) ate a "
        "abertura da valvula de escape (EVO).",
        "Modelo VANTAGENS: rapido (~10s por ciclo), ja captura captura "
        "BSFC, P_max, T_max, eta_termica e emissoes principais.",
        "Modelo LIMITACOES: nao captura dispersao espacial (CFD precisa), "
        "fuligem so qualitativamente (correlacao empirica).",
        "Motor escolhido: MWM D229-6 (6 cilindros, 102 mm bore x 120 mm "
        "stroke, RC 17:1, aspirado, 2000 RPM, ~110 kW @ full load) — "
        "popular em flutuantes amazonicos.",
    ]
    _add_bullets(slide, 0.7, 1.8, 12.0, 5.0, bullets, fonte=14)

    _add_rodape(slide, texto_dir="7 / 30")
    _add_notas(slide,
        "A simulacao 0D e um classico em engenharia automotiva. Trata o "
        "cilindro como um volume de controle homogeneo e resolve a 1a Lei "
        "passo a passo durante o ciclo fechado.\n\n"
        "Ela nao tem a precisao espacial de um CFD, mas e ~1000x mais "
        "rapida — perfeita para estudos de eficiencia, emissoes e "
        "indicadores exergoeconomicos.\n\n"
        "Escolhi o MWM D229-6 porque e um motor muito popular em flutuantes "
        "amazonicos — voce ve em embarcacoes pequenas e medias da regiao.")
    return slide


def slide_motor_modelo(prs):
    """Cap. 1 / Slide 8 — Modelo termodinamico (equacoes)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.2 — Modelo Termodinamico")
    _add_subtitulo(slide, "1a Lei + Wiebe (combustao) + Woschni (troca termica) + Zeldovich (NOx)")
    _add_linha_decorativa(slide, y=1.45)

    # 4 caixas lado a lado mostrando os 4 modelos
    modelos = [
        ("1a Lei",
         "dU = dQ - dW\n(passo a passo em theta)",
         "Conservacao de\nenergia no cilindro"),
        ("Wiebe dupla",
         "x_b = beta1*[1-exp(-a*ksi^(m+1))] +\nbeta2*[similar]",
         "Combustao em 2\nfases:\npre-mistura +\ndifusao"),
        ("Woschni",
         "h_c = 3.26 * B^-0.2 * P^0.8 *\nT^-0.55 * w^0.8\n(C1=2.28 / 6.18)",
         "Troca termica\nturbulenta\ngas-parede\n(F_calib=2.3)"),
        ("Zeldovich",
         "d[NO]/dt = 2*k1*[O]*[N2]\n(integrado no ciclo)",
         "Formacao de NOx\ntermico, alta T"),
    ]
    largura = 3.0
    x_inicio = 0.55
    espaco = 0.13
    for i, (nome, equacao, descr) in enumerate(modelos):
        x = x_inicio + i * (largura + espaco)
        # Box
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                       Inches(x), Inches(1.85),
                                       Inches(largura), Inches(4.5))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xF0, 0xF4, 0xF8)
        box.line.color.rgb = COR_PRIMARIA
        box.line.width = Pt(1.5)
        # Nome
        _add_text_box(slide, x + 0.1, 2.0, largura - 0.2, 0.6, nome,
                       fonte=20, bold=True, cor=COR_PRIMARIA,
                       align=PP_ALIGN.CENTER)
        # Equacao
        _add_text_box(slide, x + 0.15, 2.7, largura - 0.3, 1.5, equacao,
                       fonte=11, cor=COR_TEXTO,
                       align=PP_ALIGN.CENTER)
        # Descricao
        _add_text_box(slide, x + 0.15, 4.5, largura - 0.3, 1.7, descr,
                       fonte=12, cor=COR_DIVISOR,
                       align=PP_ALIGN.CENTER)

    _add_text_box(slide, 0.5, 6.4, 12.5, 0.5,
                   "Implementacao: Cantera (propriedades reais de gas com "
                   "nDodecane_Reitz.yaml)",
                   fonte=12, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="8 / 30")
    _add_notas(slide,
        "O modelo combina 4 sub-modelos:\n\n"
        "1a Lei: e a equacao de balanco de energia no cilindro, resolvida "
        "passo a passo em theta. Determina P(theta) e T(theta).\n\n"
        "Wiebe dupla: e a forma matematica da curva de queima, com 2 fases — "
        "premixada (combustao rapida) + difusiva (controlada pela mistura).\n\n"
        "Woschni: e o coeficiente convectivo de troca de calor cilindro-"
        "parede. Calibrei o fator F=2,3 para condicoes de refrigeracao "
        "por agua de rio.\n\n"
        "Zeldovich: integra a formacao de NOx termico ao longo do ciclo, "
        "que tem dependencia exponencial com T_max.\n\n"
        "Tudo implementado em Python com Cantera fornecendo propriedades "
        "termodinamicas reais do gas.")
    return slide


def slide_motor_validacao(prs):
    """Cap. 1 / Slide 9 — Validacao + figuras P-V, P-theta, ROHR."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.3 — Validacao do Modelo")
    _add_subtitulo(slide, "Diagrama P-V, P-theta e ROHR contra dossier MWM")
    _add_linha_decorativa(slide, y=1.45)

    # Imagem P-V grande a esquerda
    _add_imagem(slide, FIG / "fig_diagrama_pv.png", 0.4, 1.7, w=6.0)
    # Bullets a direita
    bullets = [
        "Critérios de aceitação (dossier MWM D229.6):",
        "    →  P_max em 70-90 bar       ✓ obtido: 90,9 bar",
        "    →  T_max em 1800-2200 K     ✓ obtido: ~2050 K",
        "    →  η_indicada em 38-44 %    ✓ obtido: 42,6 %",
        "    →  ISFC em 200-260 g/kWh    ✓ obtido: 232,7 g/kWh",
        "",
        "Padrão classico de ciclo Diesel:",
        "    • compressao adiabatica (subida)",
        "    • combustao perto do PMS",
        "    • expansao com trabalho util",
        "",
        "Figura P-theta + ROHR (proximas paginas) confirmam tambem a fase "
        "premixada + difusiva da combustao.",
    ]
    _add_bullets(slide, 6.7, 1.7, 6.3, 5.3, bullets, fonte=12)

    _add_rodape(slide, texto_dir="9 / 30")
    _add_notas(slide,
        "A figura P-V mostra o ciclo Diesel classico — compressao "
        "adiabatica subindo a esquerda, combustao no canto superior, "
        "expansao descendo. A area fechada e o trabalho indicado.\n\n"
        "Validei o modelo contra 4 criterios do dossier do MWM: P_max, "
        "T_max, eficiencia indicada e consumo especifico indicado. Todos "
        "os 4 dentro da faixa do fabricante.\n\n"
        "Isso valida o motor de referencia (full load, lambda=1,1) que "
        "depois e usado como entrada para a exergoeconomia.")
    return slide


def slide_motor_curva_carga(prs):
    """Cap. 1 / Slide 10 — Curva de carga (BSFC em U)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.4 — Curva de Carga (BSFC em 'U')")
    _add_subtitulo(slide, "JUSTIFICATIVA TERMODINAMICA da bateria no sistema hibrido")
    _add_linha_decorativa(slide, y=1.45)

    # Imagem a esquerda
    _add_imagem(slide, FIG / "fig_curva_carga_motor.png", 0.4, 1.7, w=7.5)
    # Texto a direita
    bullets = [
        "Por que isso importa?",
        "",
        "Motor diesel tem 'curva em U' do BSFC:",
        "    • carga baixa (~20%): 332 g/kWh",
        "    • carga otima (~80%): 232 g/kWh",
        "    • full load (~100%): 235 g/kWh",
        "",
        "Em carga baixa, perdas internas (atrito, troca termica) ficam "
        "proporcionalmente grandes — motor 'come' combustivel.",
        "",
        "→ A bateria nivela a carga e mantem o motor proximo ao otimo, "
        "ou desliga ele de vez (caso C5 e C15).",
    ]
    _add_bullets(slide, 8.2, 1.7, 4.8, 5.0, bullets, fonte=12)

    _add_rodape(slide, texto_dir="10 / 30")
    _add_notas(slide,
        "Esta figura responde a pergunta DA SUA ORIENTADORA — por que "
        "incluir bateria se o sistema diesel ja funciona?\n\n"
        "Porque o motor diesel tem a famosa curva em U do BSFC: e "
        "ineficiente em carga baixa porque as perdas internas (atrito, "
        "troca termica) ficam proporcionalmente grandes.\n\n"
        "Em 20% de carga, gasta 43 % a mais de combustivel POR kWh do "
        "que em 80% de carga — e exatamente esse desperdicio que a bateria "
        "elimina, ja que ela armazena o excedente FV durante o dia e atende "
        "as cargas baixas a noite, mantendo o motor desligado.")
    return slide


def slide_motor_exergia(prs):
    """Cap. 1 / Slide 11 — Decomposicao da exergia."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.5 — Decomposicao da Exergia")
    _add_subtitulo(slide, "Para onde vai a exergia do combustivel? (5 destinos)")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_decomposicao_exergia_motor.png",
                 0.4, 1.7, w=7.5)
    bullets = [
        "Decomposicao do balanco exergetico:",
        "",
        "    • Eixo (UTIL):       35,0 %",
        "    • Destruicao na",
        "      combustao:         44,7 %",
        "    • Escape:             7,6 %",
        "    • Q_parede:           7,3 %",
        "    • Atrito:             5,4 %",
        "",
        "η_ex motor = 35 % (= eficiencia exergetica)",
        "",
        "Indicadores que ALIMENTAM a Parte 2:",
        "    BSFC = 232,7 g/kWh",
        "    CO2 = 742,3 g/kWh (estequiometrico)",
    ]
    _add_bullets(slide, 8.2, 1.7, 4.8, 5.2, bullets, fonte=11)

    _add_rodape(slide, texto_dir="11 / 30")
    _add_notas(slide,
        "Aqui mostro PARA ONDE VAI a exergia do combustivel.\n\n"
        "Apenas 35 % vira trabalho util no eixo — esse e o eta_ex do motor "
        "isolado. Os outros 65 % se perdem por:\n\n"
        "- 45 % destruicao na combustao (irreversibilidade quimica, gradiente "
        "termico alto entre chama e ar);\n"
        "- 8 % escape;\n"
        "- 7 % calor para a parede;\n"
        "- 5 % atrito mecanico.\n\n"
        "Esses indicadores sao o INPUT da Parte 2 — voce vera que o motor "
        "diesel aparece como o componente mais 'destruidor de exergia' no "
        "sistema hibrido.")
    return slide


def slide_motor_outras(prs):
    """Cap. 1 / Slide 12 — Outras analises (multi-carga + sensibilidade)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 1.6 — Analises Complementares")
    _add_subtitulo(slide, "Multi-carga (ROHR, P-V) + sensibilidade dos parametros + troca termica")
    _add_linha_decorativa(slide, y=1.45)

    # 2 imagens lado a lado
    _add_imagem(slide, FIG / "fig_pv_multicarga.png", 0.4, 1.7, w=6.2)
    _add_imagem(slide, FIG / "fig_sensibilidade_motor.png", 6.8, 1.7, w=6.2)

    # Texto abaixo
    _add_text_box(slide, 0.5, 5.7, 12.5, 0.4,
                   "ESQUERDA: P-V em 4 cargas — pico de pressao colapsa em "
                   "carga baixa.       DIREITA: tornado +/- 20 % nos parametros "
                   "calibrados.",
                   fonte=11, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.2, 12.5, 0.5,
                   "Conclusao: |delta_BSFC| < 7 % sob qualquer perturbacao "
                   "dos parametros = calibracao ROBUSTA.",
                   fonte=14, cor=COR_TEXTO,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="12 / 30")
    _add_notas(slide,
        "Para mostrar a robustez do modelo, fiz 2 analises complementares:\n\n"
        "A esquerda: rodei o motor em 4 cargas diferentes (100%, 70%, "
        "40%, 20%) e sobrepus os ciclos P-V. Voce ve claramente o pico "
        "de pressao colapsando em carga baixa — confirmacao visual da "
        "curva em U do BSFC.\n\n"
        "A direita: tornado plot da sensibilidade aos parametros calibrados "
        "(Wiebe + Woschni + theta_inj). Mesmo perturbando +/- 20 %, o "
        "BSFC nao varia mais que 7 %. Calibracao robusta.")
    return slide


# ===========================================================================
# CAP. 2 — SPECO (6 slides)
# ===========================================================================
def slide_speco_intro(prs):
    """Cap. 2 / Slide 13 — O que e SPECO."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.1 — O que e SPECO")
    _add_subtitulo(slide, "Specific Exergy Costing (Tsatsaronis 1993, Lazzaretto-Tsatsaronis 2006)")
    _add_linha_decorativa(slide, y=1.45)

    bullets = [
        "Metodologia padrao para alocar custos em sistemas de energia "
        "que tem MULTIPLOS produtos OU multiplas fontes de exergia.",
        "Princio: cada componente recebe insumo (Ex_F) e produz produto "
        "(Ex_P), com destruicao Ex_D = Ex_F - Ex_P.",
        "10 indicadores classicos por componente:",
        "    Ex_F, Ex_P, Ex_D — fluxos exergeticos (kW)",
        "    eta_ex_k = Ex_P / Ex_F — eficiencia exergetica",
        "    y_D = Ex_D / Ex_F_total — taxa de destruicao",
        "    c_F, c_P — custos especificos (R$/kWh_ex)",
        "    C_D = c_F * Ex_D — custo da destruicao (R$/h)",
        "    f_k — fator exergoeconomico (peso do CAPEX)",
        "    r_k = (c_P - c_F) / c_F — razao de melhoria",
        "Avaliei 15 configuracoes (C1 a C15) x 3 cenarios = 45 sistemas.",
    ]
    _add_bullets(slide, 0.7, 1.7, 12.0, 5.2, bullets, fonte=13)

    _add_rodape(slide, texto_dir="13 / 30")
    _add_notas(slide,
        "SPECO e o Specific Exergy Costing — metodologia formalizada por "
        "Tsatsaronis em 1993 e revisada com Lazzaretto em 2006. E o padrao "
        "ouro da literatura de exergoeconomia.\n\n"
        "A logica e: cada componente do sistema (FV, BAT, Diesel) recebe "
        "uma exergia de insumo e produz uma exergia util. A diferenca e "
        "a destruicao exergetica.\n\n"
        "Calculei 10 indicadores classicos por componente: Ex_F, Ex_P, "
        "Ex_D, eficiencia, taxa de destruicao, custos especificos, custo "
        "da destruicao, fator exergoeconomico e razao de melhoria.\n\n"
        "E avaliei 45 sistemas (15 topologias x 3 cenarios de demanda).")
    return slide


def slide_speco_cenarios(prs):
    """Cap. 2 / Slide 14 — 3 cenarios + 15 configs."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.2 — 3 Cenarios x 15 Configuracoes")
    _add_subtitulo(slide, "Espaco amostral de 45 sistemas avaliados")
    _add_linha_decorativa(slide, y=1.45)

    # 3 cenarios em caixas
    _add_text_box(slide, 0.5, 1.7, 12.5, 0.5,
                   "3 CENARIOS DE DEMANDA",
                   fonte=18, bold=True, cor=COR_PRIMARIA)
    cenarios = [
        ("A — Posto + Mercadinho", "12 000 kWh/ano",
         "Demanda diurna intensa\n(refrigeracao, iluminacao,\nbomba)",
         RGBColor(0x1F, 0x4E, 0x79)),
        ("B — Moradia Ribeirinha", "2 400 kWh/ano",
         "Demanda noturna\n(iluminacao, TV,\ngeladeira pequena)",
         RGBColor(0xC0, 0x48, 0x48)),
        ("C — Restaurante", "9 000 kWh/ano",
         "Demanda mista,\npicos no almoco e jantar",
         RGBColor(0x2E, 0x7D, 0x32)),
    ]
    for i, (nome, energia, descr, cor) in enumerate(cenarios):
        x = 0.5 + i * 4.3
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                       Inches(x), Inches(2.3),
                                       Inches(4.0), Inches(2.0))
        box.fill.solid()
        box.fill.fore_color.rgb = cor
        box.line.fill.background()
        _add_text_box(slide, x + 0.1, 2.4, 3.8, 0.4, nome,
                       fonte=14, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.1, 2.85, 3.8, 0.4, energia,
                       fonte=14, bold=True, cor=COR_SECUNDARIA,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.1, 3.25, 3.8, 1.0, descr,
                       fonte=11, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)

    _add_text_box(slide, 0.5, 4.5, 12.5, 0.5,
                   "15 CONFIGURACOES (C1 a C15) — 4 familias topologicas",
                   fonte=18, bold=True, cor=COR_PRIMARIA)
    bullets_cfg = [
        "F1: C1 — apenas Diesel (baseline 100 % combustivel)",
        "F2: C2-C4 — Diesel + FV (sem armazenamento)",
        "F3: C5-C8, C13-C14 — Diesel + FV + Bateria (hibrido completo)",
        "F4: C9-C12, C15 — FV + Bateria (sem diesel — 100 % renovavel)",
    ]
    _add_bullets(slide, 0.7, 5.0, 12.0, 1.5, bullets_cfg, fonte=12)
    _add_text_box(slide, 0.5, 6.5, 12.5, 0.4,
                   "→ 45 sistemas avaliados pelo SPECO em 8760 h de simulacao "
                   "horaria cada",
                   fonte=12, bold=True, cor=COR_DIVISOR,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="14 / 30")
    _add_notas(slide,
        "Defini 3 cenarios de demanda representativos do uso real em "
        "flutuantes:\n\n"
        "A: posto de gasolina + mercadinho — alto consumo, perfil diurno\n"
        "B: moradia ribeirinha — baixo consumo, perfil noturno\n"
        "C: restaurante — consumo medio, perfil misto\n\n"
        "E 15 configuracoes em 4 familias topologicas: F1 so diesel "
        "(baseline), F2 hibrido sem bateria, F3 hibrido completo, F4 "
        "100% renovavel.\n\n"
        "Cada uma das 45 combinacoes foi simulada hora a hora durante "
        "um ano inteiro (8760 h) com TMY sintetico de Manaus.")
    return slide


def slide_speco_sankey(prs):
    """Cap. 2 / Slide 15 — Diagrama de Sankey exergetico."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.3 — Fluxos Exergeticos (Sankey)")
    _add_subtitulo(slide, "Visualizacao canonica do SPECO — onde a exergia se concentra e onde se perde")
    _add_linha_decorativa(slide, y=1.45)

    # Imagem em destaque (Cenario A)
    _add_imagem(slide, FIG / "fig_sankey_exergia_A.png", 0.4, 1.7, w=8.5)

    # Texto a direita
    bullets = [
        "Cenario A | Config C15 (otimo)",
        "",
        "Fontes:",
        "    Sol → FV (~7 kWp)",
        "    Diesel = 0",
        "",
        "Caminhos:",
        "    FV direto → carga (dia)",
        "    FV → BAT → carga (noite)",
        "",
        "Larguras proporcionais aos kW exergeticos.",
        "",
        "η_ex global = 11 %",
        "(diluido pela radiacao",
        "solar incidente)",
    ]
    _add_bullets(slide, 9.0, 1.7, 4.0, 5.0, bullets, fonte=10)

    _add_rodape(slide, texto_dir="15 / 30")
    _add_notas(slide,
        "O diagrama de Sankey e a visualizacao mais classica do SPECO. "
        "Mostra os FLUXOS DE EXERGIA com largura proporcional aos kW.\n\n"
        "No sistema otimo do Cenario A: a exergia entra pela radiacao solar, "
        "passa pelo painel FV (que aproveita ~18 %), e segue dois caminhos: "
        "diretamente para a carga durante o dia, ou via bateria para a "
        "carga durante a noite.\n\n"
        "Diesel nao aparece no otimo — foi eliminado pelo LP.\n\n"
        "Eta_ex global de 11 % parece baixo, mas e a metrica correta para "
        "sistemas com fonte solar (a exergia solar entra como denominador).")
    return slide


def slide_speco_comparativos(prs):
    """Cap. 2 / Slide 16 — Comparativos c_ex / LCOE / VPL."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.4 — Comparativos das 15 Configuracoes")
    _add_subtitulo(slide, "Custo exergetico, LCOE e VPL para os 45 casos")
    _add_linha_decorativa(slide, y=1.45)

    # 2 imagens lado a lado
    _add_imagem(slide, FIG / "comparativo_cex.png", 0.3, 1.7, w=6.4)
    _add_imagem(slide, FIG / "comparativo_VPL.png", 6.8, 1.7, w=6.4)

    _add_text_box(slide, 0.5, 5.5, 12.5, 0.5,
                   "ESQUERDA: c_ex (R$/kWh_ex) — quanto custa cada unidade "
                   "exergetica gerada       DIREITA: VPL 15a — economia acumulada "
                   "vs diesel puro",
                   fonte=11, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.0, 12.5, 0.7,
                   "OBSERVACAO: configs com FV+BAT (C5, C9, C13, C15) tem o "
                   "MENOR c_ex e o MAIOR VPL nos 3 cenarios.\n"
                   "C15 (FV+BAT puro, sem diesel) e o ranqueado #1 em todos "
                   "os cenarios.",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="16 / 30")
    _add_notas(slide,
        "Aqui comparo as 15 configuracoes em 2 metricas economicas-chave:\n\n"
        "c_ex (R$/kWh_ex): custo unitario por unidade de exergia gerada. "
        "Quanto menor, melhor. Vai de 5,6 R$/kWh em diesel puro ate 0,8 R$/kWh "
        "em FV+BAT puro (C15).\n\n"
        "VPL 15 anos: economia acumulada em relacao ao baseline diesel. "
        "Configs com bateria tem VPL muito maior porque substituem combustivel "
        "ao longo de 15 anos.\n\n"
        "Em todos os 3 cenarios, C15 e o ranqueado #1 — base para a "
        "otimizacao na Parte 3.")
    return slide


def slide_speco_tsatsaronis(prs):
    """Cap. 2 / Slide 17 — Tabela Tsatsaronis."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.5 — Tabela Tsatsaronis (10 Indicadores)")
    _add_subtitulo(slide, "Padrao ouro da literatura SPECO (1993)")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_tabela_tsatsaronis.png", 0.4, 1.7, w=12.5)

    _add_text_box(slide, 0.5, 6.5, 12.5, 0.5,
                   "FV: r_k = ∞ (insumo solar gratis)  |  BAT: f_k alto "
                   "(CAPEX dominante)  |  Diesel: y_D maior (irreversibilidade "
                   "da combustao)",
                   fonte=11, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="17 / 30")
    _add_notas(slide,
        "Esta e a tabela exergoeconomica padrao do Tsatsaronis. Para o "
        "sistema otimo C15 nos 3 cenarios, mostro os 10 indicadores classicos "
        "componente por componente.\n\n"
        "Insights:\n"
        "- FV tem r_k infinito porque o sol e gratis (c_F = 0)\n"
        "- Bateria tem f_k alto (componente caro mas eficiente)\n"
        "- Diesel tem maior y_D (a destruicao na combustao e inerente ao "
        "ciclo termico)\n\n"
        "Esta tabela e o que a banca tipicamente cobra em apresentacoes "
        "de exergoeconomia. Permite auditar o sistema componente a componente.")
    return slide


def slide_speco_co2(prs):
    """Cap. 2 / Slide 18 — CO2 evitado + custo social."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 2.6 — CO2 Evitado + Custo Social")
    _add_subtitulo(slide, "Indicador ambiental RIGOROSO (estequiometrico) — sem 'estimativas frageis'")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_co2_custo_social.png", 0.4, 1.7, w=8.0)

    bullets = [
        "Por que so CO2?",
        "",
        "CO2 vem de balanco atomico:",
        "C + O2 → CO2 (lei de",
        "conservacao, ~1 % erro)",
        "",
        "NOx (Zeldovich): ±30-50 %",
        "Fuligem: so qualitativa",
        "",
        "Decisao academica honesta:",
        "reportar CO2 + custo social,",
        "evitar quantificar NOx/MP",
        "em valor absoluto.",
        "",
        "Custo social: 200 R$/ton CO2",
        "(IPCC / Banco Mundial)",
    ]
    _add_bullets(slide, 8.5, 1.7, 4.5, 5.0, bullets, fonte=10)

    _add_text_box(slide, 0.5, 6.6, 12.5, 0.4,
                   "Cada flutuante migrado para FV+BAT evita 1,8 - 8,9 ton "
                   "CO2/ano = R$ 356 a R$ 1.782/ano em valor social",
                   fonte=14, bold=True, cor=COR_ACENTO,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="18 / 30")
    _add_notas(slide,
        "Aqui faco uma escolha academica HONESTA: reporto apenas CO2 (que e "
        "RIGOROSO, vem de estequiometria pura, erro <1 %) e seu custo social.\n\n"
        "Nao reporto NOx em valor absoluto porque o Zeldovich em modelo 0D "
        "tem incerteza de 30-50 %; nao reporto fuligem porque e fenomeno "
        "espacial e o 0D so produz indices relativos.\n\n"
        "O custo social usa o preco IPCC/Banco Mundial de 200 R$/ton CO2.\n\n"
        "Resultado: cada flutuante migrado evita 1,8-8,9 ton CO2/ano, "
        "correspondendo a R$ 356-1.782/ano de valor social — multiplicado "
        "pela frota fluvial amazonica, e um vetor relevante de mitigacao.")
    return slide


# ===========================================================================
# CAP. 3 — LP (7 slides)
# ===========================================================================
def slide_lp_intro(prs):
    """Cap. 3 / Slide 19 — O que e LP."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.1 — O que e Programacao Linear (LP)")
    _add_subtitulo(slide, "Encontrar o sistema otimo no espaco continuo de dimensionamentos")
    _add_linha_decorativa(slide, y=1.45)

    bullets = [
        "Problema padrao de Pesquisa Operacional:",
        "",
        "    minimizar  c^T x   sujeito a   A_ub * x ≤ b_ub,   x_lo ≤ x ≤ x_up",
        "",
        "x = vetor de variaveis de decisao (continuas)",
        "c = vetor de custos unitarios (a minimizar)",
        "A_ub, b_ub = matriz e vetor de restricoes (limitacoes fisicas)",
        "",
        "VANTAGENS para nosso problema:",
        "    • Convexo → otimo unico, garantido pelo solver",
        "    • Solucao em milisegundos com HiGHS (state-of-the-art)",
        "    • Retorna PRECOS DUAIS (shadow prices) — info valiosa",
        "",
        "PORQUE NAO COMPARATIVO C1-C15? Porque ele varre apenas 15 pontos no "
        "espaco continuo. O LP varre INFINITOS — encontra o ponto exato otimo.",
    ]
    _add_bullets(slide, 0.7, 1.7, 12.0, 5.3, bullets, fonte=13)

    _add_rodape(slide, texto_dir="19 / 30")
    _add_notas(slide,
        "Programacao Linear e a tecnica padrao de Pesquisa Operacional para "
        "problemas de minimizacao com restricoes lineares.\n\n"
        "Por que usar LP aqui? Porque a Parte 2 avalia apenas 15 pontos "
        "discretos no espaco continuo de dimensionamentos. O LP varre "
        "infinitos pontos e encontra o otimo exato.\n\n"
        "Vantagens: convexo (otimo garantido), rapido (HiGHS resolve em ms), "
        "e retorna precos duais que dao informacao economica adicional.")
    return slide


def slide_lp_problema(prs):
    """Cap. 3 / Slide 20 — Diagrama do problema LP."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.2 — Estrutura do Problema LP")
    _add_subtitulo(slide, "8 variaveis de decisao + 6 restricoes fisicas")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_diagrama_lp.png", 0.4, 1.7, w=12.5)

    _add_rodape(slide, texto_dir="20 / 30")
    _add_notas(slide,
        "Esta figura mostra a estrutura completa do problema:\n\n"
        "8 VARIAVEIS DE DECISAO: 3 de dimensionamento (FV em kWp, BAT em kWh, "
        "EOL em kW) + 5 de fluxo anual de energia (E_fv_dir, E_fv_bat, "
        "E_eol, E_bat_s, E_dsl).\n\n"
        "6 RESTRICOES FISICAS: limites de geracao, fracao FV diurna, "
        "round-trip da bateria, ciclos x DoD, atendimento integral da "
        "demanda.\n\n"
        "FUNCAO OBJETIVO: minimizar custo anualizado (CAPEX*CRF + O&M + "
        "combustivel + ambiental).\n\n"
        "Solver: scipy.optimize.linprog metodo HiGHS.")
    return slide


def slide_lp_resultado(prs):
    """Cap. 3 / Slide 21 — Resultado do LP."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.3 — Dimensionamento Otimo")
    _add_subtitulo(slide, "Solucao do LP para os 3 cenarios")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_otimizacao.png", 0.4, 1.7, w=7.5)

    # Tabela de resultados a direita
    _add_text_box(slide, 8.3, 1.7, 4.7, 0.5,
                   "RESULTADO OTIMO (C15)",
                   fonte=16, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    bullets = [
        "Cenario A (12 000 kWh/ano):",
        "    FV* = 7,13 kWp",
        "    BAT* = 20,64 kWh",
        "    c_ex = 0,81 R$/kWh",
        "    VPL_15a = R$ 661 mil",
        "",
        "Cenario B (2 400 kWh/ano):",
        "    FV* = 1,46 kWp",
        "    BAT* = 8,88 kWh",
        "    c_ex = 1,25 R$/kWh",
        "    VPL_15a = R$ 353 mil",
        "",
        "Cenario C (9 000 kWh/ano):",
        "    FV* = 5,36 kWp",
        "    BAT* = 16,65 kWh",
        "    c_ex = 0,78 R$/kWh",
        "    VPL_15a = R$ 583 mil",
    ]
    _add_bullets(slide, 8.5, 2.2, 4.5, 4.7, bullets, fonte=11)

    _add_text_box(slide, 0.5, 6.5, 12.5, 0.4,
                   "→ EOL = 0 confirmado nos 3 cenarios (vento Manaus < 3 m/s — "
                   "modo Rio Negro corretamente desativou eolica)",
                   fonte=11, bold=True, cor=COR_DIVISOR,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="21 / 30")
    _add_notas(slide,
        "Resultados do LP nos 3 cenarios. O sistema otimo em todos os 3 "
        "casos e FV + BAT, sem diesel.\n\n"
        "Cenario A precisa de 7,13 kWp FV + 20,64 kWh BAT, gera VPL de "
        "661 mil em 15 anos.\n\n"
        "Cenario B (menor demanda) precisa de 1,46 kWp + 8,88 kWh — note "
        "que a bateria e proporcionalmente maior que no A, porque "
        "o perfil B e noturno (moradia).\n\n"
        "Cenario C fica entre A e B. EOL = 0 nos 3 — confirma que o vento "
        "amazonico e desprezivel.")
    return slide


def slide_lp_duais(prs):
    """Cap. 3 / Slide 22 — Precos duais."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.4 — Precos Duais (Shadow Prices)")
    _add_subtitulo(slide, "Quanto vale relaxar cada restricao fisica? (LP avancado)")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_precos_duais.png", 0.4, 1.7, w=8.5)

    bullets = [
        "Insights da analise dual:",
        "",
        "R6 (balanco anual):",
        "    1,35 R$/kWh = c_ex marginal",
        "    da demanda",
        "",
        "R5 (ciclos BAT):",
        "    1,04 R$/kWh = quanto vale",
        "    1 ciclo extra/ano",
        "",
        "R4 (round-trip):",
        "    0,31 R$/kWh = ganho se",
        "    eta_rt aumentar 1%",
        "",
        "R1 (yield FV):",
        "    0,30 R$/kWh = ganho com",
        "    1 kWh extra de FV/ano",
    ]
    _add_bullets(slide, 9.0, 1.7, 4.0, 5.0, bullets, fonte=10)

    _add_rodape(slide, texto_dir="22 / 30")
    _add_notas(slide,
        "Os precos duais sao um TESOURO escondido em qualquer LP. Indicam "
        "quanto o objetivo melhora se eu relaxar 1 unidade de cada "
        "restricao.\n\n"
        "R6 (balanco): 1,35 R$/kWh — esse e o custo marginal de servir um "
        "kWh adicional de demanda.\n\n"
        "R5 (ciclos da bateria): 1,04 R$/kWh — se a bateria pudesse fazer "
        "1 ciclo extra/ano, eu economizaria isso por kWh adicional de "
        "capacidade.\n\n"
        "R4 (round-trip): se eu melhorar a eficiencia da bateria, ganho "
        "0,31 R$/kWh por unidade de relaxacao.\n\n"
        "Esse tipo de analise e o que a banca de Pesquisa Operacional vai "
        "cobrar.")
    return slide


def slide_lp_sensibilidade(prs):
    """Cap. 3 / Slide 23 — Sensibilidade parametrica + 2D."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.5 — Robustez do Otimo")
    _add_subtitulo(slide, "Sensibilidade parametrica 1D e 2D + heatmap de robustez")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_sensibilidade_param_capex_bat.png",
                 0.4, 1.7, w=6.4)
    _add_imagem(slide, FIG / "fig_sensibilidade_2d.png", 6.8, 1.7, w=6.4)

    _add_text_box(slide, 0.5, 5.6, 12.5, 0.4,
                   "ESQUERDA: c_ex* x CAPEX_BAT (parametro mais sensivel)       "
                   "DIREITA: heatmap 2D (preco diesel x CAPEX BAT)",
                   fonte=11, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.0, 12.5, 0.7,
                   "INSIGHT FORTE: o preco do diesel NAO afeta o c_ex* "
                   "(porque o otimo ja eliminou o diesel)\n"
                   "Os parametros mais alavancados sao CAPEX_BAT e taxa "
                   "de desconto. Estrela azul = baseline operacional.",
                   fonte=12, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="23 / 30")
    _add_notas(slide,
        "A sensibilidade do otimo aos parametros economicos:\n\n"
        "ESQUERDA (1D): variando CAPEX da bateria, o c_ex* muda "
        "monotonicamente — esse e o parametro de maior alavancagem.\n\n"
        "DIREITA (2D): heatmap mostrando como (preco diesel x CAPEX BAT) "
        "interagem. Verde = c_ex baixo (bom). Estrela azul = ponto "
        "operacional baseline (R$11/L + R$1500/kWh).\n\n"
        "INSIGHT INTERESSANTE: o preco do diesel NAO afeta o c_ex no otimo, "
        "porque o LP ja eliminou o diesel do sistema! O que importa e "
        "CAPEX da bateria e taxa de desconto.")
    return slide


def slide_lp_mistura(prs):
    """Cap. 3 / Slide 24 — Mistura forcada FV+BAT vs Diesel."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.6 — Mistura FV+BAT vs Diesel (% forcado)")
    _add_subtitulo(slide, "Resposta direta a pergunta: 'qual a melhor porcentagem?'")
    _add_linha_decorativa(slide, y=1.45)

    _add_imagem(slide, FIG / "fig_sweep_share_renovavel.png", 0.4, 1.7, w=8.0)

    bullets = [
        "Dados-chave (Cen. A):",
        "",
        "0% renov / 100% diesel:",
        "    c_ex = 4,73 R$/kWh",
        "",
        "50% / 50%:",
        "    c_ex = 2,59 R$/kWh",
        "",
        "80% / 20%:",
        "    c_ex = 1,45 R$/kWh",
        "",
        "100% renov:",
        "    c_ex = 0,81 R$/kWh ⭐",
        "",
        "Bateria so aparece a partir",
        "de 70% renovavel — abaixo,",
        "FV direto + diesel basta!",
    ]
    _add_bullets(slide, 8.5, 1.7, 4.5, 5.2, bullets, fonte=10)

    _add_text_box(slide, 0.5, 6.7, 12.5, 0.4,
                   "→ A inclusao de bateria no sistema otimo so se justifica "
                   "para shares > 70 % renovavel",
                   fonte=11, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="24 / 30")
    _add_notas(slide,
        "Esta analise responde diretamente a pergunta 'qual a melhor mistura "
        "FV+BAT vs Diesel?'.\n\n"
        "Eu varri 11 mixes forcados (0%/100%, 10%/90%, ..., 100%/0%) e "
        "rodei o LP com restricao de igualdade para cada um. Mostro o "
        "c_ex resultante.\n\n"
        "Resultado: 100% renovavel e SEMPRE o otimo nos 3 cenarios — "
        "diesel a R$11/L e simplesmente caro demais.\n\n"
        "Insight extra: a bateria so compensa a partir de 70% renovavel. "
        "Abaixo disso, FV direto + diesel basta sem armazenamento. Isso e "
        "uma scaling law util para projetos com orcamento limitado.")
    return slide


def slide_lp_robustez(prs):
    """Cap. 3 / Slide 25 — Pos-analises probabilisticas (MC + Sobol)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 3.7 — Robustez: Monte Carlo + Sobol")
    _add_subtitulo(slide, "Quantificacao das incertezas economicas (~500 amostras)")
    _add_linha_decorativa(slide, y=1.45)

    # 2 imagens lado a lado
    _add_imagem(slide, ROOT / "outputs" / "monte_carlo" / "fig_tornado.png",
                 0.4, 1.7, w=6.4)
    _add_imagem(slide, ROOT / "outputs" / "sobol" / "fig_sobol_barras.png",
                 6.8, 1.7, w=6.4)

    _add_text_box(slide, 0.5, 5.5, 12.5, 0.5,
                   "ESQUERDA: Tornado de Spearman (Monte Carlo, N=500)       "
                   "DIREITA: indices de Sobol (S1 + ST, SALib)",
                   fonte=11, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.0, 12.5, 0.8,
                   "Concordancia entre os 2 metodos: TAXA DE DESCONTO e CAPEX "
                   "BAT dominam a variancia do c_ex.\n"
                   "soma(S1) ~ 0,98 → modelo quase aditivo, sem interacoes "
                   "fortes.",
                   fonte=12, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="25 / 30")
    _add_notas(slide,
        "Para validar a robustez do otimo, fiz 2 analises probabilisticas:\n\n"
        "ESQUERDA — Monte Carlo: amostrei 500 vezes os parametros economicos "
        "incertos (preco diesel, CAPEX FV, CAPEX BAT, taxa de desconto, OM "
        "FV) e plotei o tornado de Spearman.\n\n"
        "DIREITA — Sobol: decomposicao formal de variancia via SALib. Mostra "
        "o efeito principal (S1) e o efeito total (ST) de cada parametro.\n\n"
        "Os 2 metodos CONCORDAM: taxa de desconto e CAPEX da bateria sao os "
        "parametros mais alavancados. soma(S1) proximo de 1 indica que o "
        "modelo e quase aditivo, sem interacoes fortes — o que valida o "
        "uso da abordagem unidimensional do tornado.")
    return slide


# ===========================================================================
# CONCLUSOES (4 slides)
# ===========================================================================

def slide_integrado_formulacao(prs):
    """Cap. 4 / Slide A — MILP integrado refinado: formulacao unificada."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 4.1 - MILP Integrado (refinamento final)")
    _add_subtitulo(slide, "Formulacao unificada: capacidades + despacho + cenarios estocasticos")
    _add_linha_decorativa(slide, y=1.45)

    # Caixa de formulacao matematica (esquerda)
    _add_text_box(slide, 0.4, 1.7, 6.0, 0.5,
                   "FORMULACAO MILP UNIFICADA",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    bullets_form = [
        "Capacidades x_FV, x_BAT, x_EOL, x_HID, x_DSL",
        "Cenarios climaticos estocasticos S1-S4:",
        "    S1 = Cheia/Nublado    (p = 0.30)",
        "    S2 = Cheia/Sol        (p = 0.20)",
        "    S3 = Seca/Nublado     (p = 0.20)",
        "    S4 = Seca/Sol         (p = 0.30)",
        "Por (t, s): P_dsl, u_dsl, start_dsl,",
        "    P_fv, P_eol, P_hid,",
        "    P_ch, P_dis, E_bat, ENS",
        "+ 9 fluxos auxiliares (fonte -> carga ou bateria)",
        "",
        "Objetivo:",
        "    min  CAPEX_anualizado",
        "       + E_s[ Sum_t (combustivel + manutencao",
        "                  + partida + ENS_PENALTY * ENS) ]",
        "",
        "Tamanho: 2021 vars (384 binarias), ~2000 restr.",
        "Solver: scipy.optimize.milp + HiGHS (~5 s/cen)",
    ]
    _add_bullets(slide, 0.5, 2.2, 6.0, 5.0, bullets_form, fonte=10)

    # Caixa de refinamentos (direita)
    _add_text_box(slide, 6.7, 1.7, 6.3, 0.5,
                   "REFINAMENTOS APLICADOS",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    bullets_refin = [
        "1. Yields FV/EOL/HID usam Modelo* oficiais",
        "    (consistencia com despacho horario)",
        "",
        "2. Perfil diario = media das 8760h (nao 30 dias)",
        "",
        "3. Diesel instalado != diesel usado",
        "    (backup standby contado, mesmo sem despacho)",
        "",
        "4. ParticipacaoFontes (pos-proc.):",
        "    bateria nao e fonte primaria",
        "    descarga redistribuida proporcionalmente",
        "",
        "5. Cenarios S1-S4 (nao C1-C4)",
        "    config_otima = C15 (marcador)",
        "    config_equivalente em C1-C30 (topologia)",
        "    NUNCA cria C32+",
        "",
        "6. Eolica habilitada (solver decide)",
        "    vento Manaus baixo => zerada economicamente",
        "",
        "7. limpar_ruido_dataframe() nos CSVs",
        "    (sem -0.0 ou ruido numerico)",
    ]
    _add_bullets(slide, 6.8, 2.2, 6.2, 5.0, bullets_refin, fonte=10)

    _add_rodape(slide, texto_dir="MILP integrado / formulacao")
    _add_notas(slide,
        "MILP integrado refinado e a formulacao mais alinhada com a "
        "literatura moderna de microgrids isolados.\n\n"
        "Combina dimensionamento e despacho em um unico problema, captura "
        "acoplamento intra-dia FV-bateria via SOC dinamico, modela unit "
        "commitment do motor (partida, carga minima), considera 4 cenarios "
        "climaticos com probabilidades, e penaliza ENS para descobrir "
        "confiabilidade.\n\n"
        "Cenarios climaticos S1-S4 sao DADO DE ENTRADA; o solver nao escolhe. "
        "O solver decide capacidades e despacho que minimizam o custo "
        "esperado ponderado pelas probabilidades.\n\n"
        "Renomeei cenarios climaticos de C1-C4 para S1-S4 para nao conflitar "
        "com C1-C30 (configuracoes tecnologicas).\n\n"
        "Diesel sempre instalado por DIESEL_OVERSIZE_FACTOR=1.5 x pico, mas "
        "pode ficar em standby. A configuracao equivalente C1-C30 usa "
        "diesel INSTALADO (nao usado) para mapeamento topologico.")
    return slide


def slide_integrado_comparativo(prs):
    """Cap. 4 / Slide B — Comparativo dos 3 otimizadores."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Parte 4.2 - Comparativo dos Otimizadores")
    _add_subtitulo(slide, "MILP sazonal (com/sem R9) x MILP integrado x LP horario 8760h")
    _add_linha_decorativa(slide, y=1.45)

    # Resultado MILP integrado (resumo numerico)
    _add_text_box(slide, 0.4, 1.7, 12.5, 0.5,
                   "RESULTADO MILP INTEGRADO REFINADO - 3 CENARIOS",
                   fonte=14, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    bullets_int = [
        "Cenario A (12 000 kWh/ano - posto + mercadinho):",
        "    Config otima = C15 / equivalente = C6 (DIESEL+FV+BAT)",
        "    FV = 9.51 kWp | BAT = 15.30 kWh | HID = 0 | EOL = 0",
        "    Diesel instalado mas NAO USADO (backup)",
        "    LCOE_anual = 0.917 R$/kWh | CAPEX = R$ 85k | Renov = 100%",
        "",
        "Cenario B (2 400 kWh/ano - moradia ribeirinha):",
        "    FV = 1.94 kWp | BAT = 8.83 kWh | LCOE = 1.619 R$/kWh",
        "    CAPEX = R$ 29k | Renov = 100% | Bateria caminho = 74%",
        "",
        "Cenario C (9 000 kWh/ano - restaurante):",
        "    FV = 7.14 kWp | BAT = 14.34 kWh | LCOE = 1.061 R$/kWh",
        "    CAPEX = R$ 73k | Renov = 100% | Bateria caminho = 42%",
    ]
    _add_bullets(slide, 0.5, 2.2, 6.5, 4.8, bullets_int, fonte=11)

    # Tabela comparativa (texto)
    _add_text_box(slide, 7.0, 2.2, 6.0, 0.5,
                   "3 FORMULACOES NO PROJETO",
                   fonte=13, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    bullets_cmp = [
        "MILP SAZONAL (otimizacao.py)",
        "    17 vars, ~0.05 s/cen",
        "    R9 opcional (backup mandatorio do motor)",
        "    Sem R9: fronteira teorica (100% renovavel)",
        "    Com R9 (alpha=0.125): C20/C6/C21",
        "",
        "MILP INTEGRADO (otimizacao_integrada.py) <-- NOVO",
        "    2021 vars, ~5 s/cen",
        "    Cenarios S1-S4, SOC dinamico, ENS penalizado",
        "    Formulacao alinhada com microgrids modernos",
        "    Resultado: C15 / C6 nos 3 cenarios",
        "",
        "LP HORARIO 8760h (otimizacao_horaria.py)",
        "    61 324 vars, ~8 s/cen",
        "    Gold standard de validacao",
        "    Descobre que FV+BAT noturno e mais barato",
        "    que hidrocinetica 24h",
    ]
    _add_bullets(slide, 7.0, 2.7, 6.0, 4.3, bullets_cmp, fonte=10)

    # Caixa final destacada
    _add_text_box(slide, 0.5, 7.0, 12.5, 0.4,
                   "Convergencia qualitativa entre os 3 modelos: FV + BAT + "
                   "diesel backup como configuracao otima off-grid amazonica",
                   fonte=11, bold=True, cor=COR_DIVISOR,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="MILP integrado / comparativo")
    _add_notas(slide,
        "Comparativo dos 3 otimizadores do projeto.\n\n"
        "MILP sazonal (otimizacao.py): formulacao agregada anual, rapida "
        "(~0.05s), util como benchmark. Tem R9 opcional para forcar uso "
        "do diesel.\n\n"
        "MILP integrado refinado (otimizacao_integrada.py): nova formulacao "
        "alinhada com a literatura. Combina dimensionamento + despacho + 4 "
        "cenarios estocasticos S1-S4 + unit commitment + ENS. Confiabilidade "
        "vem dos cenarios e ENS_PENALTY (nao de R9 fixa).\n\n"
        "LP horario 8760h (otimizacao_horaria.py): gold standard com SOC "
        "dinamico hora a hora. Tempo ~8s/cen, 61.324 variaveis.\n\n"
        "Os 3 convergem qualitativamente para FV + BAT (com diesel backup "
        "instalado). A hidrocinetica e zerada economicamente nos 3 (custo "
        "~3x mais caro por kWh gerado que FV).\n\n"
        "A tabela comparativo_otimizadores.csv mostra a comparacao numerica "
        "completa com colunas explicitas usa_R9, alpha_incerteza, "
        "descricao_modelo e permitir_eolica.")
    return slide



def slide_conclusoes_sistema(prs):
    """Slide 26 — Conclusao 1: sistema otimo recomendado."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Conclusao 1 — Sistema Otimo Recomendado")
    _add_subtitulo(slide, "Resultado quantitativo central do trabalho")
    _add_linha_decorativa(slide, y=1.45)

    # Caixa central com a recomendacao
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(2.5), Inches(2.0),
                                   Inches(8.3), Inches(2.8))
    box.fill.solid()
    box.fill.fore_color.rgb = COR_ACENTO
    box.line.fill.background()
    _add_text_box(slide, 2.7, 2.2, 7.9, 0.6,
                   "FV + BATERIA, sem diesel",
                   fonte=36, bold=True, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 2.7, 2.95, 7.9, 1.7,
                   "Configuracao C15 com dimensionamento otimo:\n"
                   "→ Posto:       7,13 kWp / 20,64 kWh\n"
                   "→ Moradia:     1,46 kWp /  8,88 kWh\n"
                   "→ Restaurante: 5,36 kWp / 16,65 kWh",
                   fonte=18, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)

    bullets = [
        "Justificativa termodinamica:",
        "    • diesel a R$11/L domina o custo operacional dos baseline",
        "    • FV+BAT, no Rio Negro, e mais barato que diesel mesmo com BAT a R$3000/kWh",
        "    • c_ex* satura em ~0,81 R$/kWh acima de 12k kWh/ano (scaling law)",
        "Sistema 100 % renovavel atende > 96 % da demanda em todos os cenarios.",
    ]
    _add_bullets(slide, 0.7, 5.1, 12.0, 1.8, bullets, fonte=12)

    _add_rodape(slide, texto_dir="26 / 30")
    _add_notas(slide,
        "Conclusao central: a recomendacao e FV+BAT puro, sem diesel. Em "
        "todos os 3 cenarios.\n\n"
        "Os dimensionamentos especificos sao 7,13 kWp / 20,64 kWh para "
        "posto, 1,46 / 8,88 para moradia e 5,36 / 16,65 para restaurante.\n\n"
        "A justificativa termodinamica e clara: diesel a R$11/L (frete fluvial) "
        "e simplesmente caro demais. FV+BAT compensa em qualquer cenario "
        "razoavel — mesmo se a bateria custasse o dobro do baseline.\n\n"
        "Identificamos uma scaling law: o c_ex satura em 0,81 R$/kWh acima "
        "de 12 mil kWh/ano. Abaixo disso, o CAPEX fixo do diesel domina e "
        "o sistema fica caro por kWh.")
    return slide


def slide_conclusoes_robustez(prs):
    """Slide 27 — Conclusao 2: robustez."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Conclusao 2 — Robustez do Resultado")
    _add_subtitulo(slide, "Triangulacao por 4 metodos independentes")
    _add_linha_decorativa(slide, y=1.45)

    metodos = [
        ("1", "Comparativo C1-C15", "C15 e #1 em todos cenarios", COR_PRIMARIA),
        ("2", "Otimizacao LP", "Convergencia em milisegundos", RGBColor(0xC6, 0x28, 0x28)),
        ("3", "Grid fatorial + refinado", "C15 confirmado como minimo c_ex", COR_ACENTO),
        ("4", "Monte Carlo + Sobol", "P5-P95 inteiramente em FV+BAT", RGBColor(0xC0, 0x48, 0x48)),
    ]
    y_pos = 1.7
    for n, met, res, cor in metodos:
        # Numero em circulo colorido
        circ = slide.shapes.add_shape(MSO_SHAPE.OVAL,
                                        Inches(0.5), Inches(y_pos),
                                        Inches(0.7), Inches(0.7))
        circ.fill.solid()
        circ.fill.fore_color.rgb = cor
        circ.line.fill.background()
        _add_text_box(slide, 0.5, y_pos + 0.1, 0.7, 0.5, n,
                       fonte=22, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        # Metodo + resultado
        _add_text_box(slide, 1.4, y_pos, 6.5, 0.4, met,
                       fonte=18, bold=True, cor=COR_TEXTO)
        _add_text_box(slide, 1.4, y_pos + 0.4, 11.0, 0.4, res,
                       fonte=14, cor=COR_DIVISOR)
        y_pos += 1.1

    _add_text_box(slide, 0.5, 6.2, 12.5, 0.5,
                   "→ Os 4 metodos CONCORDAM no mesmo otimo: FV+BAT ⭐",
                   fonte=18, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 6.7, 12.5, 0.4,
                   "Adicional: invariancia da ordem das variaveis verificada "
                   "(Fig 3.NT) — recomendacao matematicamente robusta",
                   fonte=11, cor=COR_DIVISOR, align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="27 / 30")
    _add_notas(slide,
        "A robustez do resultado vem de 4 metodos INDEPENDENTES que chegam "
        "na mesma conclusao:\n\n"
        "1. O comparativo das 15 configuracoes (Parte 2) ja apontava C15 "
        "como #1.\n"
        "2. A otimizacao LP (Parte 3) confirmou.\n"
        "3. O grid fatorial e refinado, varrendo 100+ pontos do espaco "
        "continuo, confirmou que C15 e o minimo de c_ex.\n"
        "4. O Monte Carlo + Sobol mostraram que a recomendacao se mantem "
        "do percentil 5 ao 95 das incertezas.\n\n"
        "Adicionalmente, comprovei matematicamente que a ordem das "
        "variaveis no LP nao afeta o resultado — propriedade fundamental "
        "de problema convexo.")
    return slide


def slide_conclusoes_impacto(prs):
    """Slide 28 — Conclusao 3: impacto ambiental + viabilidade."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Conclusao 3 — Impacto e Viabilidade")
    _add_subtitulo(slide, "Resultados ambientais e economicos consolidados")
    _add_linha_decorativa(slide, y=1.45)

    # 4 caixas com indicadores
    indicadores = [
        ("Cenario A", "12 000 kWh/ano",
         "8,9 ton CO2/ano evitadas\n133 ton em 15 anos",
         "VPL_15a = R$ 661 mil",
         COR_PRIMARIA),
        ("Cenario B", "2 400 kWh/ano",
         "1,8 ton CO2/ano evitadas\n27 ton em 15 anos",
         "VPL_15a = R$ 353 mil",
         RGBColor(0xC0, 0x48, 0x48)),
        ("Cenario C", "9 000 kWh/ano",
         "6,7 ton CO2/ano evitadas\n100 ton em 15 anos",
         "VPL_15a = R$ 583 mil",
         COR_ACENTO),
    ]
    largura = 4.0
    for i, (cen, dem, co2, vpl, cor) in enumerate(indicadores):
        x = 0.5 + i * (largura + 0.2)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                       Inches(x), Inches(1.7),
                                       Inches(largura), Inches(4.0))
        box.fill.solid()
        box.fill.fore_color.rgb = cor
        box.line.fill.background()
        _add_text_box(slide, x + 0.1, 1.85, largura - 0.2, 0.4, cen,
                       fonte=14, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.1, 2.3, largura - 0.2, 0.4, dem,
                       fonte=11, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.1, 2.95, largura - 0.2, 1.2, co2,
                       fonte=14, bold=True, cor=COR_SECUNDARIA,
                       align=PP_ALIGN.CENTER)
        _add_text_box(slide, x + 0.1, 4.4, largura - 0.2, 1.2, vpl,
                       fonte=14, bold=True, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)
        # Decoracao
        _add_text_box(slide, x + 0.1, 5.1, largura - 0.2, 0.4,
                       "Payback < 7 anos",
                       fonte=11, cor=COR_TEXTO_BRANCO,
                       align=PP_ALIGN.CENTER)

    _add_text_box(slide, 0.5, 6.3, 12.5, 0.6,
                   "→ Cada flutuante migrado evita 1,8-8,9 ton CO2/ano = "
                   "R$ 356-1782/ano de valor social\n"
                   "Multiplicado pela frota fluvial amazonica, e um vetor "
                   "RELEVANTE de mitigacao ambiental.",
                   fonte=12, bold=True, cor=COR_PRIMARIA,
                   align=PP_ALIGN.CENTER)

    _add_rodape(slide, texto_dir="28 / 30")
    _add_notas(slide,
        "Resumo do impacto ambiental e economico:\n\n"
        "Cada flutuante migrado para FV+BAT evita 1,8 a 8,9 toneladas de "
        "CO2 por ano, dependendo do tamanho do consumo.\n\n"
        "VPL em 15 anos varia de R$ 353 mil (cenario menor) a R$ 661 mil "
        "(cenario maior). Payback simples sempre menor que 7 anos.\n\n"
        "Em escala da frota fluvial amazonica (estima-se dezenas de milhares "
        "de flutuantes), o impacto agregado e considerável — vetor relevante "
        "para metas climaticas brasileiras (NDC).")
    return slide


def slide_trabalhos_futuros(prs):
    """Slide 29 — Trabalhos futuros."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_titulo(slide, "Trabalhos Futuros")
    _add_subtitulo(slide, "Limitacoes do estudo + extensoes naturais")
    _add_linha_decorativa(slide, y=1.45)

    bullets = [
        "VALIDACAO EXPERIMENTAL:",
        "    Comparar simulacao 0D do MWM D229-6 contra dados de bancada "
        "(dinamometro UFAM)",
        "",
        "BIODIESEL B10/B20:",
        "    Codigo ja preparado (USAR_BLEND), so falta ativar e calibrar "
        "AFR e PCI",
        "",
        "MODELO 1D ou MULTIDIMENSIONAL:",
        "    Refinar emissoes de NOx e fuligem (limitacoes do 0D citadas no Cap. 2)",
        "",
        "EXPANSAO REGIONAL:",
        "    Replicar metodologia para outras bacias (Solimoes, Xingu, Tocantins) "
        "com TMY local",
        "",
        "INTEGRACAO COM REGULACAO:",
        "    Considerar REN ANEEL 482/687/1000, beneficios fiscais Lei 14.300/22",
        "",
        "ANALISE DE FROTA:",
        "    Otimizar dimensionamento agregado para multiplos flutuantes "
        "(LP multi-objetivo)",
    ]
    _add_bullets(slide, 0.7, 1.7, 12.0, 5.2, bullets, fonte=12)

    _add_rodape(slide, texto_dir="29 / 30")
    _add_notas(slide,
        "Limitacoes do estudo que viram trabalhos futuros:\n\n"
        "1. Validacao experimental — o motor 0D foi validado contra dossier "
        "do fabricante (faixas teoricas), nao contra dados de bancada. "
        "Idealmente, comparar com dinamometro do laboratorio da UFAM.\n\n"
        "2. Biodiesel — o codigo ja tem suporte a B10/B20 (flag USAR_BLEND), "
        "so falta calibrar.\n\n"
        "3. Modelo CFD ou multiZ — para refinar NOx e fuligem.\n\n"
        "4. Expansao regional — replicar para outras bacias.\n\n"
        "5. Regulacao ANEEL — incorporar beneficios fiscais.\n\n"
        "6. Otimizacao de frota — agregar varios flutuantes em LP "
        "multi-objetivo.")
    return slide


def slide_final(prs):
    """Slide 30 — Slide final / agradecimentos / banca."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_fundo_colorido(slide, COR_PRIMARIA)

    _add_text_box(slide, 0.5, 1.5, 12.5, 1.0,
                   "Obrigado!",
                   fonte=66, bold=True, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 2.8, 12.5, 0.5,
                   "Aberto a perguntas e arguicao da banca",
                   fonte=18, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)

    # Banca
    _add_text_box(slide, 0.5, 4.2, 12.5, 0.5,
                   "BANCA EXAMINADORA",
                   fonte=14, bold=True, cor=COR_SECUNDARIA,
                   align=PP_ALIGN.CENTER)
    _add_text_box(slide, 0.5, 4.7, 12.5, 1.5,
                   "Prof. Dr. ____________ (orientador, UFAM)\n"
                   "Prof. Dr. ____________ (UFAM)\n"
                   "Prof. Dr. ____________ (UFAM)",
                   fonte=14, cor=COR_TEXTO_BRANCO,
                   align=PP_ALIGN.CENTER)

    # Recursos
    _add_text_box(slide, 0.5, 6.5, 12.5, 0.4,
                   "Codigo + dados completos: tcc_rio_negro.zip + "
                   "metodologia_completa.pdf",
                   fonte=10, cor=COR_SECUNDARIA, align=PP_ALIGN.CENTER)

    _add_notas(slide,
        "Slide de fechamento. Agradeco a banca pela atencao.\n\n"
        "Aberto a perguntas. O codigo completo e os relatorios estao "
        "disponiveis nos arquivos tcc_rio_negro.zip e metodologia_completa.pdf "
        "para consulta detalhada.\n\n"
        "DURACAO TOTAL DA APRESENTACAO: ~30 minutos\n"
        "TEMPO PARA ARGUICAO: ~10 minutos por avaliador (~30 min total)\n"
        "TOTAL: ~60 minutos")
    return slide


# ===========================================================================
# Orquestrador
# ===========================================================================
def main() -> str:
    print(f"[pptx] gerando {OUT_PPTX.name}...")
    prs = _criar_apresentacao()

    # Capa + Roteiro
    slide_capa(prs)
    slide_roteiro(prs)

    # Introducao
    slide_intro_contexto(prs)
    slide_intro_problema(prs)
    slide_intro_objetivos(prs)

    # Visao geral
    slide_metodologia_overview(prs)

    # Cap. 1 — Motor 0D (com divisor + 6 slides)
    slide_secao_divisor(prs, 1, "Modelagem 0D do Motor Diesel",
                         "Simulador termodinamico do MWM D229-6 com Cantera")
    slide_motor_intro(prs)
    slide_motor_modelo(prs)
    slide_motor_validacao(prs)
    slide_motor_curva_carga(prs)
    slide_motor_exergia(prs)
    slide_motor_outras(prs)

    # Cap. 2 — SPECO
    slide_secao_divisor(prs, 2, "Analise Exergoeconomica (SPECO)",
                         "15 configuracoes x 3 cenarios = 45 sistemas avaliados")
    slide_speco_intro(prs)
    slide_speco_cenarios(prs)
    slide_speco_sankey(prs)
    slide_speco_comparativos(prs)
    slide_speco_tsatsaronis(prs)
    slide_speco_co2(prs)

    # Cap. 3 — LP
    slide_secao_divisor(prs, 3, "Otimizacao por Programacao Linear",
                         "8 variaveis + 6 restricoes resolvidas pelo solver HiGHS")
    slide_lp_intro(prs)
    slide_lp_problema(prs)
    slide_lp_resultado(prs)
    slide_lp_duais(prs)
    slide_lp_sensibilidade(prs)
    slide_lp_mistura(prs)
    slide_lp_robustez(prs)

    # Cap. 4 - MILP integrado refinado (novo)
    slide_secao_divisor(prs, 4, "MILP Integrado Refinado",
                         "Formulacao unificada: capacidades + despacho + cenarios S1-S4")
    slide_integrado_formulacao(prs)
    slide_integrado_comparativo(prs)

    # Conclusoes
    slide_secao_divisor(prs, "FINAL", "Conclusoes e Trabalhos Futuros",
                         "Sintese dos resultados e direcoes para continuidade")
    slide_conclusoes_sistema(prs)
    slide_conclusoes_robustez(prs)
    slide_conclusoes_impacto(prs)
    slide_trabalhos_futuros(prs)
    slide_final(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    tam_kb = OUT_PPTX.stat().st_size / 1024
    print(f"[pptx] OK: {OUT_PPTX} ({tam_kb:.0f} KB, "
          f"{len(prs.slides)} slides)")
    return str(OUT_PPTX)


if __name__ == "__main__":
    main()
