# Otimização de Sistemas Híbridos para Estruturas Flutuantes no Rio Negro

Código fonte do Trabalho de Conclusão de Curso de **Engenharia Mecânica** da Universidade do Estado do Amazonas (UEA), Manaus, 2026.

**Autor:** Gabriel Queiroz Rego
**Orientador:** Prof. Dr. Rubelmar Maia de Azevedo Cruz Neto
**Coorientador:** Prof. Dr. Ricardo Wilson Aguiar da Cruz

---

## Objetivo

Dimensionar a configuração ótima de sistema híbrido (Diesel + FV TOPCon + Bateria LFP + Eólica + Hidrocinética fluvial) para estruturas flutuantes ribeirinhas no Rio Negro, integrando:

1. **Simulação 0D** do motor diesel MWM D229-6 (dupla Wiebe + Woschni + Zeldovich estendido + Cantera)
2. **Análise exergoeconômica SPECO** com os dez indicadores de Tsatsaronis
3. **Otimização MILP integrada** combinando dimensionamento, despacho horário, unit commitment e cenários climáticos estocásticos
4. **Projeção econômica** de 15 anos (VPL, TIR, IBC, payback, LCOE, CO₂ acumulado)

## Estrutura

```
src/                            # Pipeline Python (36 módulos)
├── motor_0d.py                 # Simulador 0D do MWM D229-6
├── fontes_renovaveis.py        # 5 tecnologias (FV, EOL, BAT, DSL, HID)
├── otimizacao_integrada.py     # MILP integrado v5 (HEADLINE)
├── otimizacao_horaria.py       # LP horário 8.760 h (gold standard)
├── despacho.py                 # Despacho horário sequencial
├── exergoeconomia.py           # SPECO 10 indicadores Tsatsaronis
├── progressao_linear.py        # Projeção VPL 15 anos
├── main.py                     # Orquestrador da pipeline
└── ...                         # Análises auxiliares (MC, Sobol, grids)
tests/                          # 329 testes pytest
requirements.txt                # Dependências
```

## Instalação

```bash
git clone https://github.com/gabrielqr-stack/C-digo-tcc.git
cd C-digo-tcc
pip install -r requirements.txt
```

## Uso rápido

```bash
# Pipeline rápida (~3 min, pula simulação do motor)
python src/main.py --skip-motor

# Pipeline completa (~30 min, inclui Monte Carlo + Sobol)
python src/main.py --all-analyses

# Testes
pytest tests/
```

## Dependências principais

- `scipy.optimize.milp` + solver HiGHS — resolução dos MILPs
- `numpy`, `pandas` — manipulação numérica e tabular
- `matplotlib` — geração das figuras
- `cantera` — cinética química detalhada do motor 0D
- `SALib` — análise de sensibilidade Sobol

## Resultado central

A configuração ótima identificada é **C6 (Diesel + FV + Bateria)** nos três cenários estudados (posto comercial flutuante, residência ribeirinha, restaurante flutuante), com fração renovável de ~87,5 % e economia de combustível superior a 86 % frente ao baseline diesel puro.

## Licença

Código disponibilizado para fins acadêmicos. Para uso comercial ou contato, abrir issue no repositório.
