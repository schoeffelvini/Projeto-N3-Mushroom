
# Mushroom Intelligence

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

## Sobre o projeto

O Mushroom Intelligence é um projeto acadêmico desenvolvido para a disciplina de Ciência de Dados, utilizando técnicas de análise exploratória e Machine Learning para classificar cogumelos.

O sistema utiliza características físicas presentes em uma base de dados para identificar padrões e comparar o desempenho de dois algoritmos de classificação.

## Pergunta de pesquisa

É possível identificar se um cogumelo é comestível ou venenoso com base em suas características físicas?

## Objetivos

- Analisar as características presentes na base de dados.
- Identificar padrões relacionados à classificação.
- Realizar a limpeza e preparação dos dados.
- Treinar diferentes modelos de Machine Learning.
- Avaliar e comparar o desempenho dos modelos.
- Desenvolver um dashboard interativo para apresentação dos resultados.

## Base de dados

A base utilizada foi disponibilizada pelo UCI Machine Learning Repository.

- Dataset: Mushroom
- Total de registros: 8.124
- Atributos originais: 22
- Variável-alvo: poisonous
- Cogumelos classificados como comestíveis: 4.208
- Cogumelos classificados como venenosos: 3.916

Fonte: https://archive.ics.uci.edu/dataset/73/mushroom

## Metodologia

O desenvolvimento foi organizado com base na metodologia CRISP-DM:

1. Entendimento do negócio.
2. Entendimento dos dados.
3. Preparação dos dados.
4. Modelagem.
5. Avaliação.
6. Implantação.

A implantação acadêmica foi realizada por meio de um dashboard interativo desenvolvido com Streamlit.

## Preparação dos dados

Durante a preparação foram realizados os seguintes processos:

- Tratamento de 2.480 valores ausentes.
- Verificação de registros duplicados.
- Remoção da coluna constante veil-type.
- Transformação das variáveis categóricas com One-Hot Encoding.
- Codificação da variável-alvo.
- Separação estratificada dos dados.

### Distribuição dos conjuntos

| Conjunto | Registros |
|---|---:|
| Treinamento | 6.499 |
| Teste | 1.625 |
| Total | 8.124 |

Após a codificação, os 21 atributos utilizados foram transformados em 116 colunas.

## Modelos utilizados

### Decision Tree

Algoritmo de classificação baseado em uma estrutura de árvore, permitindo interpretar as decisões realizadas pelo modelo.

- Profundidade: 7
- Número de folhas: 14

### Random Forest

Algoritmo que combina múltiplas árvores de decisão para realizar classificações, buscando melhorar a estabilidade e a capacidade de generalização.

## Resultados

### Validação cruzada

| Métrica | Decision Tree | Random Forest |
|---|---:|---:|
| Acurácia | 99,9692% | 100% |
| Precisão | 100% | 100% |
| Recall | 99,9362% | 100% |
| F1-Score | 99,9681% | 100% |
| Tempo de treinamento | 0,0240 s | 0,2291 s |

### Avaliação no conjunto de teste

| Métrica | Decision Tree | Random Forest |
|---|---:|---:|
| Acurácia | 100% | 100% |
| Precisão | 100% | 100% |
| Recall | 100% | 100% |
| F1-Score | 100% | 100% |
| Acertos | 1.625 | 1.625 |
| Erros | 0 | 0 |
| Falsos negativos | 0 | 0 |

Os resultados apresentados correspondem aos conjuntos utilizados neste projeto e não garantem o mesmo desempenho em dados externos.

## Análise exploratória

### Distribuição das classes

![Distribuição das classes](graficos/01_distribuicao_classes.png)

### Relação entre odor e classificação

![Análise do odor](graficos/02_odor_classificacao.png)

### Relação entre cor do chapéu e classificação

![Análise da cor](graficos/03_cor_chapeu_classificacao.png)

### Comparação dos modelos

![Comparação dos modelos](graficos/comparacao_modelos.png)

### Árvore de decisão

![Árvore de decisão](graficos/arvore_decisao.png)

## Dashboard interativo

O Mushroom Intelligence possui sete áreas principais:

| Tela | Funcionalidade |
|---|---|
| Visão geral | Indicadores e principais resultados |
| Análise exploratória | Gráficos interativos e filtros |
| Preparação dos dados | Processos de limpeza e transformação |
| Modelos e avaliação | Comparação de métricas e matrizes de confusão |
| Árvore de decisão | Visualização da estrutura do modelo |
| Demonstração | Classificação de registros de teste |
| Metodologia | Etapas do CRISP-DM e conclusões |

### Laboratório de classificação

- Seleção de registros da base de teste.
- Seleção aleatória de amostras.
- Visualização das características em português.
- Execução individual dos modelos.
- Comparação simultânea dos modelos.
- Visualização das probabilidades estimadas.
- Comparação entre classe real e classe prevista.
- Histórico de classificações durante a sessão.
- Exportação do histórico em CSV.
- Visualização dos atributos codificados.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Plotly
- Joblib
- Streamlit Option Menu
- Git e GitHub

## Estrutura do projeto

    Projeto-N3-Mushroom/
    ├── .streamlit/
    │   └── config.toml
    ├── data/
    ├── graficos/
    ├── modelos/
    ├── src/
    │   ├── 01_analise_dados.py
    │   ├── 02_preparacao_dados.py
    │   ├── 03_modelagem.py
    │   └── 04_avaliacao.py
    ├── .gitignore
    ├── app.py
    ├── requirements.txt
    └── README.md

## Como executar

### 1. Acessar a pasta do projeto

Após clonar o repositório pelo GitHub, abra a pasta do projeto no VS Code.

### 2. Instalar as dependências

    python -m pip install -r requirements.txt

### 3. Executar a análise dos dados

    python src/01_analise_dados.py

### 4. Preparar os dados

    python src/02_preparacao_dados.py

### 5. Treinar os modelos

    python src/03_modelagem.py

### 6. Avaliar os modelos

    python src/04_avaliacao.py

### 7. Iniciar o dashboard

    python -m streamlit run app.py

Acesse no navegador:

http://localhost:8501

## Conclusão

Os modelos apresentaram resultados satisfatórios na classificação dos registros da base Mushroom.

A análise exploratória demonstrou que algumas características, como o odor, possuem forte associação com a classificação, enquanto outras, como a cor do chapéu, não são suficientes isoladamente.

A Decision Tree apresentou maior facilidade de interpretação e menor tempo de treinamento. A Random Forest apresentou maior estabilidade na validação cruzada.

## Limitações

Este projeto possui finalidade exclusivamente acadêmica.

Os modelos foram treinados utilizando uma base de dados específica e não foram validados para identificar cogumelos encontrados na natureza.

A classe venenosa também inclui registros cuja comestibilidade é desconhecida.

O sistema não deve ser utilizado para tomar decisões relacionadas ao consumo de cogumelos reais.

## Integrantes

- Guilherme Worel
- Gustavo Sora
- Leon Fagner
- Vinicius Pedroso
- João Neri

## Informações acadêmicas

- Curso: Engenharia de Software
- Disciplina: Ciência de Dados
- Trabalho: Projeto N3
- Instituição: Católica de Santa Catarina
- Ano: 2026

---

**Mushroom Intelligence — Versão 2.1**

Projeto acadêmico de Ciência de Dados e Machine Learning.
