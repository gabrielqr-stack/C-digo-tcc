"""
configuracoes.py — Catalogo unificado das 30 configuracoes do sistema.

Com a hidrocinetica como 5a fonte, o numero total de combinacoes
booleanas e 2^5 - 1 = 31 (excluindo o conjunto vazio). Removendo a
combinacao "so BAT" (bateria sem nenhuma fonte de geracao - fisicamente
inviavel), temos 30 topologias reais.

ORGANIZACAO (6 grupos pela primeira fonte ENERGETICA presente):
  Grupo 1 (cinza) — apenas diesel:
      C1   DIESEL
  Grupo 2 (azul) — COM diesel (qualquer combinacao com diesel):
      C2..C16  (15 configs: 1 a 4 fontes adicionais)
  Grupo 3 (verde) — COM FV (sem diesel):
      C17..C24 (8 configs)
  Grupo 4 (verde-azul) — COM BAT (sem diesel/FV; BAT+algo):
      C25..C27 (3 configs)
  Grupo 5 (verde-claro) — COM EOL (sem diesel/FV/BAT):
      C28..C29 (2 configs)
  Grupo 6 (azul-claro) — apenas HID (sem diesel/FV/BAT/EOL):
      C30      (1 config)

Marcador da solucao otima do LP/MILP: string sentinela "OTIMO"
(NAO entry do catalogo). `config_otima="OTIMO"` indica que o
dimensionamento veio do LP/MILP; `config_equivalente` mapeia para
C1-C30 (topologia fisica nomeada).

Cada configuracao eh descrita por um dicionario booleano de fontes ativas:
    {"diesel": bool, "fv": bool, "bateria": bool, "eolica": bool, "hidro": bool}

POR QUE CONFIGURACOES SEM DIESEL CONTINUAM NO CATALOGO MAS NAO SAO ESCOLHIDAS:
-----------------------------------------------------------------------------
As 14 configs sem diesel (Grupos 3-6: C17..C30) sao mantidas no catalogo
como FRONTEIRA TEORICA / CONTROLE - mostram o que aconteceria se a
demanda pudesse ser deixada sem atendimento em momentos criticos.

Mas elas NAO sao escolhidas pela otimizacao final (filosofia v5) porque
o sistema flutuante isolado do Rio Negro opera sob INCERTEZA estrutural:
  * Dias nublados consecutivos: FV gera < 30% do nominal por 3-7 dias
    (na estacao chuvosa, eh comum);
  * Vazao do rio reduzida: hidrocinetica cai em periodos de seca
    extrema (out-nov), variabilidade interanual significativa;
  * Vento fraco: Manaus tem vento medio < 3 m/s; eolica praticamente
    nula > 70% do ano;
  * Falhas operacionais de equipamentos renovaveis ou da bateria;
  * Incertezas de demanda (eventos extraordinarios, picos sazonais).

O DIESEL COBRE essa incerteza como backup garantido. A restricao R8b
do MILP integrado v5 (`diesel_min_frac_demanda=0.125`) calibra essa
margem em 12,5% da demanda anual - valor empirico derivado do gap
entre o LP horario 8760h (gold standard idealizado, ~100% renovavel)
e o despacho horario real com incertezas (~87,5% renovavel viavel).
Configs sem diesel SAO simuladas (Cap. 2) e revelam deficits de
1-12.000 kWh/ano (confiabilidade 1,5% a 91%); o filtro
`status_financeiro == Viavel` (confiabilidade >= 99%) as exclui
automaticamente do ranking. A coluna `compativel_v5` no resumo_global
marca explicitamente quais configs respeitam essa filosofia.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


FONTES = ("diesel", "fv", "bateria", "eolica", "hidro")

# Marcador da solucao do LP/MILP (NAO entry do catalogo)
CODIGO_CONFIG_OTIMA = "OTIMO"


@dataclass(frozen=True)
class ConfiguracaoSistema:
    codigo: str                 # "C1".."C30"
    nome: str                   # rotulo curto "DIESEL+FV+BAT+HID"
    familia: int                # 1..6 (grupo de classificacao)
    cor_familia: str            # cor matplotlib
    fontes: Dict[str, bool]     # {diesel/fv/bateria/eolica/hidro: bool}
    descricao: str = ""

    def tem(self, fonte: str) -> bool:
        return bool(self.fontes.get(fonte, False))

    @property
    def tem_diesel(self) -> bool:
        return self.tem("diesel")

    @property
    def tem_fv(self) -> bool:
        return self.tem("fv")

    @property
    def tem_bateria(self) -> bool:
        return self.tem("bateria")

    @property
    def tem_eolica(self) -> bool:
        return self.tem("eolica")

    @property
    def tem_hidro(self) -> bool:
        return self.tem("hidro")


# ---------------------------------------------------------------------------
# Paleta por grupo (1-6)
# ---------------------------------------------------------------------------
COR_GRUPO_1 = "#7f7f7f"  # cinza — so diesel

# Grupo 2 (azul) — COM diesel
COR_GRUPO_2 = {
    "C2":  "#deebf7", "C3":  "#c6dbef", "C4":  "#9ecae1", "C5":  "#6baed6",
    "C6":  "#4292c6", "C7":  "#2171b5", "C8":  "#08519c", "C9":  "#08306b",
    "C10": "#041e42", "C11": "#0c2c84", "C12": "#225ea8", "C13": "#253494",
    "C14": "#1d91c0", "C15": "#41b6c4", "C16": "#7fcdbb",
}

# Grupo 3 (verde) — COM FV (sem diesel)
COR_GRUPO_3 = {
    "C17": "#e5f5e0", "C18": "#c7e9c0", "C19": "#a1d99b", "C20": "#74c476",
    "C21": "#41ab5d", "C22": "#238b45", "C23": "#006d2c", "C24": "#00441b",
}

# Grupo 4 (verde-azul) — COM BAT (sem diesel/FV)
COR_GRUPO_4 = {
    "C25": "#66c2a4", "C26": "#41ae76", "C27": "#238b45",
}

# Grupo 5 (verde-claro) — COM EOL
COR_GRUPO_5 = {
    "C28": "#ccece6", "C29": "#99d8c9",
}

# Grupo 6 (azul-claro) — so HID
COR_GRUPO_6 = "#a6cee3"

# Alias de compatibilidade (chamadas antigas a COR_FAMILIA_1/2/3/4 ainda
# funcionam; tabelas e PDF antigos chamam essas constantes)
COR_FAMILIA_1 = COR_GRUPO_1
COR_FAMILIA_2 = COR_GRUPO_2
COR_FAMILIA_3 = COR_GRUPO_3
COR_FAMILIA_4 = "#d4af37"  # dourado - reservado caso algum codigo legacy use


def _cfg(codigo, nome, familia, cor, diesel, fv, bat, eol, hidro=False,
         descricao=""):
    return ConfiguracaoSistema(
        codigo=codigo,
        nome=nome,
        familia=familia,
        cor_familia=cor,
        fontes={"diesel": diesel, "fv": fv, "bateria": bat,
                "eolica": eol, "hidro": hidro},
        descricao=descricao,
    )


# ---------------------------------------------------------------------------
# Catalogo principal — 30 configuracoes
# ---------------------------------------------------------------------------
CATALOGO: List[ConfiguracaoSistema] = [
    # ── Grupo 1 — diesel puro ─────────────────────────────────────────
    _cfg("C1",  "DIESEL",                 1, COR_GRUPO_1,
         diesel=True,  fv=False, bat=False, eol=False,
         descricao="Somente motor MWM D229.6 (baseline)."),

    # ── Grupo 2 — COM DIESEL (+1 fonte: C2..C5) ───────────────────────
    _cfg("C2",  "DIESEL+FV",              2, COR_GRUPO_2["C2"],
         diesel=True,  fv=True,  bat=False, eol=False),
    _cfg("C3",  "DIESEL+BAT",             2, COR_GRUPO_2["C3"],
         diesel=True,  fv=False, bat=True,  eol=False),
    _cfg("C4",  "DIESEL+EOL",             2, COR_GRUPO_2["C4"],
         diesel=True,  fv=False, bat=False, eol=True),
    _cfg("C5",  "DIESEL+HID",             2, COR_GRUPO_2["C5"],
         diesel=True,  fv=False, bat=False, eol=False, hidro=True),

    # ── Grupo 2 — COM DIESEL (+2 fontes: C6..C11) ─────────────────────
    _cfg("C6",  "DIESEL+FV+BAT",          2, COR_GRUPO_2["C6"],
         diesel=True,  fv=True,  bat=True,  eol=False),
    _cfg("C7",  "DIESEL+FV+EOL",          2, COR_GRUPO_2["C7"],
         diesel=True,  fv=True,  bat=False, eol=True),
    _cfg("C8",  "DIESEL+FV+HID",          2, COR_GRUPO_2["C8"],
         diesel=True,  fv=True,  bat=False, eol=False, hidro=True),
    _cfg("C9",  "DIESEL+BAT+EOL",         2, COR_GRUPO_2["C9"],
         diesel=True,  fv=False, bat=True,  eol=True),
    _cfg("C10", "DIESEL+BAT+HID",         2, COR_GRUPO_2["C10"],
         diesel=True,  fv=False, bat=True,  eol=False, hidro=True),
    _cfg("C11", "DIESEL+EOL+HID",         2, COR_GRUPO_2["C11"],
         diesel=True,  fv=False, bat=False, eol=True,  hidro=True),

    # ── Grupo 2 — COM DIESEL (+3 fontes: C12..C15) ────────────────────
    _cfg("C12", "DIESEL+FV+BAT+EOL",      2, COR_GRUPO_2["C12"],
         diesel=True,  fv=True,  bat=True,  eol=True),
    _cfg("C13", "DIESEL+FV+BAT+HID",      2, COR_GRUPO_2["C13"],
         diesel=True,  fv=True,  bat=True,  eol=False, hidro=True),
    _cfg("C14", "DIESEL+FV+EOL+HID",      2, COR_GRUPO_2["C14"],
         diesel=True,  fv=True,  bat=False, eol=True,  hidro=True),
    _cfg("C15", "DIESEL+BAT+EOL+HID",     2, COR_GRUPO_2["C15"],
         diesel=True,  fv=False, bat=True,  eol=True,  hidro=True),

    # ── Grupo 2 — COM DIESEL (+4 fontes: C16) ─────────────────────────
    _cfg("C16", "DIESEL+FV+BAT+EOL+HID",  2, COR_GRUPO_2["C16"],
         diesel=True,  fv=True,  bat=True,  eol=True,  hidro=True,
         descricao="Sistema completo com diesel (todas as 5 fontes)."),

    # ── Grupo 3 — COM FV, sem diesel (C17..C24) ───────────────────────
    _cfg("C17", "FV",                     3, COR_GRUPO_3["C17"],
         diesel=False, fv=True,  bat=False, eol=False,
         descricao="FV sem armazenamento: deficit em horario sem sol."),
    _cfg("C18", "FV+BAT",                 3, COR_GRUPO_3["C18"],
         diesel=False, fv=True,  bat=True,  eol=False),
    _cfg("C19", "FV+EOL",                 3, COR_GRUPO_3["C19"],
         diesel=False, fv=True,  bat=False, eol=True),
    _cfg("C20", "FV+HID",                 3, COR_GRUPO_3["C20"],
         diesel=False, fv=True,  bat=False, eol=False, hidro=True),
    _cfg("C21", "FV+BAT+EOL",             3, COR_GRUPO_3["C21"],
         diesel=False, fv=True,  bat=True,  eol=True,
         descricao="100% renovavel sem hidrocinetica."),
    _cfg("C22", "FV+BAT+HID",             3, COR_GRUPO_3["C22"],
         diesel=False, fv=True,  bat=True,  eol=False, hidro=True),
    _cfg("C23", "FV+EOL+HID",             3, COR_GRUPO_3["C23"],
         diesel=False, fv=True,  bat=False, eol=True,  hidro=True),
    _cfg("C24", "FV+BAT+EOL+HID",         3, COR_GRUPO_3["C24"],
         diesel=False, fv=True,  bat=True,  eol=True,  hidro=True,
         descricao="100% renovavel completo (FV + EOL + BAT + HID)."),

    # ── Grupo 4 — COM BAT, sem diesel/FV (C25..C27) ───────────────────
    _cfg("C25", "BAT+EOL",                4, COR_GRUPO_4["C25"],
         diesel=False, fv=False, bat=True,  eol=True),
    _cfg("C26", "BAT+HID",                4, COR_GRUPO_4["C26"],
         diesel=False, fv=False, bat=True,  eol=False, hidro=True),
    _cfg("C27", "BAT+EOL+HID",            4, COR_GRUPO_4["C27"],
         diesel=False, fv=False, bat=True,  eol=True,  hidro=True),

    # ── Grupo 5 — COM EOL, sem diesel/FV/BAT (C28..C29) ───────────────
    _cfg("C28", "EOL",                    5, COR_GRUPO_5["C28"],
         diesel=False, fv=False, bat=False, eol=True,
         descricao="Eolica sem armazenamento."),
    _cfg("C29", "EOL+HID",                5, COR_GRUPO_5["C29"],
         diesel=False, fv=False, bat=False, eol=True,  hidro=True),

    # ── Grupo 6 — so HID (C30) ────────────────────────────────────────
    _cfg("C30", "HID",                    6, COR_GRUPO_6,
         diesel=False, fv=False, bat=False, eol=False, hidro=True,
         descricao="Hidrocinetica isolada (sem armazenamento)."),
]


# Indexacao rapida
POR_CODIGO: Dict[str, ConfiguracaoSistema] = {c.codigo: c for c in CATALOGO}
POR_NOME:   Dict[str, ConfiguracaoSistema] = {c.nome:   c for c in CATALOGO}

# Listas uteis para iteracao
CODIGOS = [c.codigo for c in CATALOGO]                # C1..C30
CODIGOS_MANUAIS = list(CODIGOS)                       # alias (legacy)
CODIGOS_COM_DIESEL = [c.codigo for c in CATALOGO if c.tem_diesel]      # C1..C16
CODIGOS_SEM_DIESEL = [c.codigo for c in CATALOGO if not c.tem_diesel]  # C17..C30
CODIGOS_SEM_HIDRO = [c.codigo for c in CATALOGO if not c.tem_hidro]
CODIGOS_COM_HIDRO = [c.codigo for c in CATALOGO if c.tem_hidro]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get(codigo_ou_nome: str) -> ConfiguracaoSistema:
    """Busca configuracao por codigo (C1..C30) ou nome (DIESEL+FV+BAT...)."""
    if codigo_ou_nome in POR_CODIGO:
        return POR_CODIGO[codigo_ou_nome]
    if codigo_ou_nome in POR_NOME:
        return POR_NOME[codigo_ou_nome]
    for c in CATALOGO:
        if c.nome.upper() == codigo_ou_nome.upper():
            return c
    raise KeyError(f"Configuracao desconhecida: {codigo_ou_nome!r}")


def rotulo(codigo: str) -> str:
    """Rotulo estilo 'C6 — DIESEL+FV+BAT' para titulos de grafico."""
    c = get(codigo)
    return f"{c.codigo} — {c.nome}"


def cor(codigo: str) -> str:
    return get(codigo).cor_familia


def familia_de(codigo: str) -> int:
    return get(codigo).familia


def identificar_equivalente(tem_diesel: bool,
                            tem_fv: bool,
                            tem_bateria: bool,
                            tem_eolica: bool,
                            tem_hidro: bool = False,
                            tol_zero: float = 1e-6) -> Optional[ConfiguracaoSistema]:
    """Retorna a configuracao C1..C30 com exatamente o mesmo conjunto de
    fontes habilitadas.

    Usado para mapear a solucao otima LP/MILP (rotulada `config_otima="OTIMO"`)
    para sua topologia fisica nomeada no catalogo de 30 configuracoes. Como o
    catalogo agora tem 30 entries reais (sem "C15 marcador"), nao ha mais
    necessidade de excluir codigo algum do lookup.

    Convencao do projeto: a tupla `(config_otima="OTIMO", config_equivalente=X)`
    descreve sempre `X in {C1..C30}` (topologia fisica nomeada).
    """
    alvo = {"diesel": bool(tem_diesel), "fv": bool(tem_fv),
            "bateria": bool(tem_bateria), "eolica": bool(tem_eolica),
            "hidro": bool(tem_hidro)}
    for c in CATALOGO:
        if c.fontes == alvo:
            return c
    return None


if __name__ == "__main__":
    print(f"{'cod':4s} {'nome':30s} {'grp':3s} dsl  fv   bat  eol  hid")
    print("-" * 70)
    for c in CATALOGO:
        print(f"{c.codigo:4s} {c.nome:30s}  {c.familia:1d}   "
              f"{str(c.tem_diesel):5s}{str(c.tem_fv):5s}"
              f"{str(c.tem_bateria):5s}{str(c.tem_eolica):5s}"
              f"{str(c.tem_hidro):5s}")
    print(f"\nTotal: {len(CATALOGO)} configuracoes")
    print(f"Com diesel ({len(CODIGOS_COM_DIESEL)}): {CODIGOS_COM_DIESEL}")
    print(f"Sem diesel ({len(CODIGOS_SEM_DIESEL)}): {CODIGOS_SEM_DIESEL}")
    print(f"Marker config otima: '{CODIGO_CONFIG_OTIMA}'")
