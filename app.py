
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import random
from datetime import datetime

from streamlit_option_menu import option_menu

# ==========================================
# CONFIGURAÇÕES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA = BASE_DIR / "data"
GRAFICOS = BASE_DIR / "graficos"
MODELOS = BASE_DIR / "modelos"

VERDE = "#78C99C"
VERMELHO = "#DF7474"
AZUL = "#78A9E8"
FUNDO = "#101713"
CARD = "#1B2821"
TEXTO = "#E9F5EC"

CORES_CLASSES = {
    "Comestível": VERDE,
    "Venenoso": VERMELHO
}

st.set_page_config(
    page_title="Mushroom Intelligence",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# ESTILIZAÇÃO
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #31443A;
}

[data-testid="stMetric"] {
    background: #1B2821;
    border: 1px solid #31443A;
    padding: 20px;
    border-radius: 16px;
}

[data-testid="stMetricValue"] {
    color: #E9F5EC;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #B5C6BB;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}

.hero {
    background: linear-gradient(
        120deg, #193B2C, #285B43
    );
    border: 1px solid #396B50;
    padding: 24px 30px;
    border-radius: 18px;
    margin-bottom: 24px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 32px;
    margin: 0;
    padding: 0;
}

.hero p {
    color: #C5DFCE;
    font-size: 15px;
    margin: 8px 0 0;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #E9F5EC;
}

.subtitle {
    color: #9BB4A4;
    font-size: 12px;
    letter-spacing: 1px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# CARREGAMENTO DOS DADOS
# ==========================================

@st.cache_data
def carregar_dados():

    df = pd.read_csv(DATA / "mushroom.csv")

    avaliacao = pd.read_csv(
        DATA / "resultados_avaliacao.csv"
    )

    validacao = pd.read_csv(
        DATA / "resultados_validacao.csv"
    )

    return df, avaliacao, validacao


@st.cache_resource
def carregar_modelos():

    return {
        "Decision Tree": joblib.load(
            MODELOS / "decision_tree.pkl"
        ),

        "Random Forest": joblib.load(
            MODELOS / "random_forest.pkl"
        )
    }


df, avaliacao, validacao = carregar_dados()

modelos = carregar_modelos()

# ==========================================
# TRADUÇÃO DOS DADOS
# ==========================================

df_visual = df.copy()

df_visual["classificacao"] = (
    df_visual["poisonous"].map({
        "e": "Comestível",
        "p": "Venenoso"
    })
)

df_visual["odor"] = df_visual["odor"].map({
    "a": "Amêndoa",
    "l": "Anis",
    "c": "Creosoto",
    "y": "Peixe",
    "f": "Desagradável",
    "m": "Mofo",
    "n": "Sem odor",
    "p": "Pungente",
    "s": "Picante"
})

df_visual["cap-color"] = (
    df_visual["cap-color"].map({
        "n": "Marrom",
        "b": "Bege",
        "c": "Canela",
        "g": "Cinza",
        "r": "Verde",
        "p": "Rosa",
        "u": "Roxo",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo"
    })
)

# ==========================================
# FUNÇÕES VISUAIS
# ==========================================

def cabecalho(titulo, descricao):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{titulo}</h1>
            <p>{descricao}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def formatar_numero(numero):

    return f"{int(numero):,}".replace(",", ".")


def formatar_percentual(numero, casas=2):

    return f"{numero:.{casas}%}".replace(".", ",")


def estilizar_grafico(fig, altura=360):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color=TEXTO,
            size=13
        ),
        height=altura,
        margin=dict(
            l=20,
            r=20,
            t=25,
            b=20
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        hoverlabel=dict(
            bgcolor=CARD,
            font_color=TEXTO
        )
    )

    fig.update_xaxes(
        gridcolor="#31443A",
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#31443A",
        zeroline=False
    )

    return fig


def exibir_grafico(fig):

    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displaylogo": False,
            "responsive": True
        }
    )


# ==========================================
# GRÁFICO DE DISTRIBUIÇÃO
# ==========================================

def grafico_distribuicao():

    distribuicao = (
        df_visual["classificacao"]
        .value_counts()
        .reset_index()
    )

    distribuicao.columns = [
        "Classificação",
        "Quantidade"
    ]

    fig = px.pie(
        distribuicao,
        names="Classificação",
        values="Quantidade",
        hole=0.72,
        color="Classificação",
        color_discrete_map=CORES_CLASSES
    )

    fig.update_traces(
        textposition="outside",
        textinfo="percent",
        hovertemplate=(
            "%{label}<br>"
            "Quantidade: %{value}<br>"
            "Percentual: %{percent}"
            "<extra></extra>"
        )
    )

    fig.add_annotation(
        text=(
            f"<b>{formatar_numero(len(df))}</b>"
            "<br><span style='font-size:12px'>"
            "Registros</span>"
        ),
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=24, color=TEXTO)
    )

    return estilizar_grafico(fig)


# ==========================================
# GRÁFICOS EXPLORATÓRIOS
# ==========================================

def grafico_atributo(coluna, titulo_eixo):

    tabela = (
        df_visual.groupby(
            [coluna, "classificacao"]
        )
        .size()
        .reset_index(name="Quantidade")
    )

    fig = px.bar(
        tabela,
        x=coluna,
        y="Quantidade",
        color="classificacao",
        barmode="group",
        color_discrete_map=CORES_CLASSES,
        labels={
            coluna: titulo_eixo,
            "classificacao": "Classificação"
        }
    )

    fig.update_traces(
        marker_line_width=0
    )

    return estilizar_grafico(fig, 420)


# ==========================================
# COMPARAÇÃO DOS MODELOS
# ==========================================

def grafico_modelos():

    tabela = avaliacao.melt(
        id_vars="modelo",
        value_vars=[
            "acuracia",
            "precisao",
            "recall",
            "f1_score"
        ],
        var_name="Métrica",
        value_name="Resultado"
    )

    tabela["Resultado"] *= 100

    tabela["Métrica"] = tabela["Métrica"].map({
        "acuracia": "Acurácia",
        "precisao": "Precisão",
        "recall": "Recall",
        "f1_score": "F1-Score"
    })

    fig = px.bar(
        tabela,
        x="Métrica",
        y="Resultado",
        color="modelo",
        barmode="group",
        color_discrete_map={
            "Decision Tree": AZUL,
            "Random Forest": VERDE
        },
        labels={
            "modelo": "Modelo",
            "Resultado": "Desempenho (%)"
        }
    )

    fig.update_traces(
        hovertemplate="%{y:.4f}%<extra></extra>"
    )

    fig.update_yaxes(range=[0, 110])

    return estilizar_grafico(fig)


# ==========================================
# MENU LATERAL
# ==========================================

with st.sidebar:

    st.markdown("""
    <div class="brand">🍄 Mushroom</div>
    <div class="subtitle">
        INTELLIGENCE DASHBOARD
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    pagina = option_menu(
        menu_title=None,

        options=[
            "Visão geral",
            "Análise exploratória",
            "Preparação dos dados",
            "Modelos e avaliação",
            "Árvore de decisão",
            "Demonstração",
            "Metodologia"
        ],

        icons=[
            "grid-1x2",
            "bar-chart-line",
            "database-gear",
            "cpu",
            "diagram-3",
            "play-circle",
            "journal-text"
        ],

        default_index=0,

        styles={
            "container": {
                "padding": "0!important",
                "background-color": "transparent"
            },

            "icon": {
                "color": "#A9C5B3",
                "font-size": "17px"
            },

            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "5px 0",
                "padding": "12px",
                "border-radius": "9px",
                "color": "#D4E5D9",
                "--hover-color": "#263D30"
            },

            "nav-link-selected": {
                "background-color": "#285B43",
                "font-weight": "600"
            }
        }
    )

    st.divider()

    st.markdown("**Projeto N3 — Ciência de Dados**")

    st.caption(
        "Machine Learning • Python • CRISP-DM"
    )

    st.markdown(
        "[Consultar base de dados UCI]"
        "(https://archive.ics.uci.edu/dataset/73/mushroom)"
    )

    st.caption("Versão 2.2")


# ==========================================
# VISÃO GERAL
# ==========================================

if pagina == "Visão geral":

    cabecalho(
        "🍄 Mushroom Intelligence",
        "Ciência de Dados, análise exploratória "
        "e classificação com Machine Learning."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Registros analisados",
        formatar_numero(len(df))
    )

    c2.metric(
        "Melhor acurácia no teste",
        formatar_percentual(
            avaliacao["acuracia"].max()
        )
    )

    c3.metric(
        "Modelos treinados",
        len(modelos)
    )

    c4.metric(
        "Menor total de erros",
        int(avaliacao["total_erros"].min())
    )

    st.write("")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.subheader("Distribuição das classes")

            exibir_grafico(
                grafico_distribuicao()
            )

            a, b = st.columns(2)

            a.metric(
                "Comestíveis",
                formatar_numero(
                    (df["poisonous"] == "e").sum()
                )
            )

            b.metric(
                "Venenosos",
                formatar_numero(
                    (df["poisonous"] == "p").sum()
                )
            )

    with c2:

        with st.container(border=True):

            st.subheader("Desempenho dos modelos")

            exibir_grafico(
                grafico_modelos()
            )

            st.caption(
                "Resultados obtidos com os dados "
                "reservados para teste."
            )

    st.subheader("Principais descobertas")

    c1, c2, c3 = st.columns(3)

    with c1:

        with st.container(border=True):

            st.markdown("#### Base equilibrada")

            st.write(
                "As duas classes possuem quantidades "
                "semelhantes de registros."
            )

    with c2:

        with st.container(border=True):

            st.markdown("#### Odor relevante")

            st.write(
                "O odor apresenta forte associação "
                "com a classificação na base."
            )

    with c3:

        with st.container(border=True):

            st.markdown("#### Cor insuficiente")

            st.write(
                "Diversas cores de chapéu aparecem "
                "nas duas classes."
            )

    st.info(
        "Pergunta do projeto: É possível identificar "
        "se um cogumelo é comestível ou venenoso "
        "com base em suas características físicas?"
    )


# ==========================================
# ANÁLISE EXPLORATÓRIA
# ==========================================

elif pagina == "Análise exploratória":

    cabecalho(
        "Análise exploratória",
        "Identificação de padrões e relações "
        "entre as características dos dados."
    )

    aba1, aba2, aba3, aba4 = st.tabs([
        "Distribuição",
        "Odor",
        "Cor do chapéu",
        "Explorar dados"
    ])

    with aba1:

        st.subheader(
            "As classes apresentam "
            "uma distribuição equilibrada"
        )

        exibir_grafico(
            grafico_distribuicao()
        )

        st.info(
            "A distribuição equilibrada reduz "
            "o problema de desbalanceamento."
        )

    with aba2:

        st.subheader(
            "O odor apresenta forte associação "
            "com a classificação"
        )

        exibir_grafico(
            grafico_atributo(
                "odor",
                "Tipo de odor"
            )
        )

        st.info(
            "O odor apresenta padrões distintos "
            "entre as classes nesta base de dados."
        )

    with aba3:

        st.subheader(
            "A cor isoladamente não diferencia "
            "as duas classes"
        )

        exibir_grafico(
            grafico_atributo(
                "cap-color",
                "Cor do chapéu"
            )
        )

        st.info(
            "A classificação precisa considerar "
            "outras características além da cor."
        )

    with aba4:

        c1, c2 = st.columns(2)

        with c1:

            classes = st.multiselect(
                "Classificação",
                ["Comestível", "Venenoso"],
                default=[
                    "Comestível",
                    "Venenoso"
                ]
            )

        with c2:

            odores = st.multiselect(
                "Tipo de odor",
                sorted(
                    df_visual["odor"]
                    .dropna()
                    .unique()
                )
            )

        dados = df_visual[
            df_visual["classificacao"].isin(classes)
        ].copy()

        if odores:

            dados = dados[
                dados["odor"].isin(odores)
            ]

        st.metric(
            "Registros encontrados",
            formatar_numero(len(dados))
        )

        st.dataframe(
            dados,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Exportar dados filtrados",
            dados.to_csv(index=False),
            "mushroom_filtrado.csv",
            "text/csv"
        )


# ==========================================
# PREPARAÇÃO DOS DADOS
# ==========================================

elif pagina == "Preparação dos dados":

    cabecalho(
        "Preparação dos dados",
        "Limpeza, transformação e separação "
        "dos conjuntos de treinamento e teste."
    )

    X_train = pd.read_csv(DATA / "X_train.csv")
    X_test = pd.read_csv(DATA / "X_test.csv")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Valores ausentes",
        formatar_numero(
            df.replace("?", pd.NA).isna().sum().sum()
        )
    )

    c2.metric("Após tratamento", formatar_numero(
        X_train.isna().sum().sum() + X_test.isna().sum().sum()
    ))

    c3.metric(
        "Duplicatas",
        int(df.duplicated().sum())
    )

    c4.metric(
        "Atributos codificados",
        X_train.shape[1]
    )

    st.write("")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.subheader("Valores ausentes")

            ausentes = df.replace("?", pd.NA).isna().sum()

            ausentes = ausentes[
                ausentes > 0
            ].reset_index()

            ausentes.columns = [
                "Atributo",
                "Quantidade"
            ]

            fig = px.bar(
                ausentes,
                x="Atributo",
                y="Quantidade",
                color_discrete_sequence=[
                    "#E8B76A"
                ],
                text_auto=True
            )

            exibir_grafico(
                estilizar_grafico(fig, 320)
            )

    with c2:

        with st.container(border=True):

            st.subheader("Treinamento e teste")

            fig = go.Figure(
                go.Pie(
                    labels=[
                        "Treinamento",
                        "Teste"
                    ],
                    values=[
                        len(X_train),
                        len(X_test)
                    ],
                    hole=0.65,
                    marker=dict(
                        colors=[VERDE, AZUL]
                    )
                )
            )

            exibir_grafico(
                estilizar_grafico(fig, 320)
            )

    st.subheader("Tratamentos aplicados")

    tratamentos = pd.DataFrame({
        "Processo": [
            "Valores ausentes",
            "Colunas constantes",
            "Duplicatas",
            "One-Hot Encoding",
            "Variável-alvo",
            "Separação estratificada"
        ],

        "Resultado": [
            "Categoria desconhecido",
            "Remoção de veil-type",
            "Nenhuma duplicata encontrada",
            f"21 atributos → {X_train.shape[1]} colunas",
            "e = 0 | p = 1",
            "80% treinamento | 20% teste"
        ]
    })

    st.dataframe(
        tratamentos,
        hide_index=True,
        width="stretch"
    )


# ==========================================
# MODELOS E AVALIAÇÃO
# ==========================================

elif pagina == "Modelos e avaliação":

    cabecalho(
        "Desempenho dos modelos",
        "Comparação entre Decision Tree "
        "e Random Forest."
    )

    nome = st.segmented_control(
        "Selecione o modelo",
        options=list(modelos.keys()),
        default="Decision Tree",
        selection_mode="single"
    )

    if nome is None:
        nome = "Decision Tree"

    resultado = avaliacao[
        avaliacao["modelo"] == nome
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Acurácia",
        formatar_percentual(
            resultado["acuracia"]
        )
    )

    c2.metric(
        "Precisão",
        formatar_percentual(
            resultado["precisao"]
        )
    )

    c3.metric(
        "Recall",
        formatar_percentual(
            resultado["recall"]
        )
    )

    c4.metric(
        "F1-Score",
        formatar_percentual(
            resultado["f1_score"]
        )
    )

    arquivo = (
        "decision_tree"
        if nome == "Decision Tree"
        else "random_forest"
    )

    st.write("")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.subheader("Matriz de confusão")

            matriz = [
                [
                    int(resultado["verdadeiros_negativos"]),
                    int(resultado["falsos_positivos"])
                ],
                [
                    int(resultado["falsos_negativos"]),
                    int(resultado["verdadeiros_positivos"])
                ]
            ]

            fig = px.imshow(
                matriz,
                text_auto=True,
                x=["Comestível", "Venenoso"],
                y=["Comestível", "Venenoso"],
                color_continuous_scale=[
                    FUNDO,
                    "#285B43",
                    VERDE
                ],
                labels={
                    "x": "Classificação prevista",
                    "y": "Classificação real",
                    "color": "Quantidade"
                }
            )

            exibir_grafico(
                estilizar_grafico(fig, 400)
            )

    with c2:

        with st.container(border=True):

            st.subheader(
                "Categorias mais importantes"
            )

            importancia = pd.read_csv(
                DATA / f"importancia_{arquivo}.csv"
            ).head(10)

            fig = px.bar(
                importancia,
                x="importancia",
                y="atributo",
                orientation="h",
                color_discrete_sequence=[VERDE],
                labels={
                    "atributo": "Categoria codificada",
                    "importancia": "Importância"
                }
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            exibir_grafico(
                estilizar_grafico(fig, 400)
            )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Acertos",
        int(resultado["total_acertos"])
    )

    c2.metric(
        "Erros",
        int(resultado["total_erros"])
    )

    c3.metric(
        "Falsos negativos",
        int(resultado["falsos_negativos"])
    )

    st.divider()

    aba1, aba2 = st.tabs([
        "Comparação final",
        "Validação cruzada"
    ])

    with aba1:

        exibir_grafico(
            grafico_modelos()
        )

        st.dataframe(
            avaliacao.style.format({
                "acuracia": "{:.4%}",
                "precisao": "{:.4%}",
                "recall": "{:.4%}",
                "f1_score": "{:.4%}"
            }),
            hide_index=True,
            width="stretch"
        )

    with aba2:

        st.dataframe(
            validacao.style.format({
                "acuracia_cv": "{:.4%}",
                "precisao_cv": "{:.4%}",
                "recall_cv": "{:.4%}",
                "f1_cv": "{:.4%}",
                "desvio_padrao": "{:.4%}",
                "tempo_treinamento": "{:.4f} s"
            }),
            hide_index=True,
            width="stretch"
        )

        fig = px.bar(
            validacao,
            x="modelo",
            y="tempo_treinamento",
            color="modelo",
            color_discrete_sequence=[
                AZUL,
                VERDE
            ],
            labels={
                "modelo": "Modelo",
                "tempo_treinamento": "Tempo (s)"
            },
            text_auto=".4f"
        )

        st.subheader("Tempo de treinamento")

        exibir_grafico(
            estilizar_grafico(fig)
        )


# ==========================================
# ÁRVORE DE DECISÃO
# ==========================================

elif pagina == "Árvore de decisão":

    cabecalho(
        "Árvore de decisão",
        "Visualização da estrutura "
        "e interpretabilidade do modelo."
    )

    arvore = modelos["Decision Tree"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Profundidade",
        arvore.get_depth()
    )

    c2.metric(
        "Número de folhas",
        arvore.get_n_leaves()
    )

    c3.metric(
        "Número de nós",
        arvore.tree_.node_count
    )

    with st.container(border=True):

        st.image(
            str(GRAFICOS / "arvore_decisao.png"),
            width="stretch"
        )

    st.caption(
        "Visualização limitada à profundidade 3. "
        "O modelo utiliza sua estrutura completa."
    )

    with open(
        GRAFICOS / "arvore_decisao.png",
        "rb"
    ) as imagem:

        st.download_button(
            "Exportar imagem da árvore",
            imagem.read(),
            "arvore_decisao.png",
            "image/png"
        )



# ==========================================
# DEMONSTRAÇÃO ACADÊMICA
# ==========================================

elif pagina == "Demonstração":

    cabecalho(
        "Laboratório de classificação",
        "Explore amostras e compare os modelos "
        "de Machine Learning em tempo real."
    )

    st.warning(
        "Demonstração exclusivamente acadêmica. "
        "Não utilizar para avaliar a segurança "
        "do consumo de cogumelos reais."
    )

    X_test = pd.read_csv(DATA / "X_test.csv")

    y_test = pd.read_csv(
        DATA / "y_test.csv"
    )["poisonous"]

    classes = {
        0: "Comestível",
        1: "Venenoso"
    }

    # ======================================
    # TRADUÇÃO DOS ATRIBUTOS
    # ======================================

    traducoes = {
        "cap-shape": (
            "Formato do chapéu",
            {
                "b": "Sino",
                "c": "Cônico",
                "x": "Convexo",
                "f": "Plano",
                "k": "Nodoso",
                "s": "Afundado"
            }
        ),
        "cap-surface": (
            "Superfície do chapéu",
            {
                "f": "Fibrosa",
                "g": "Sulcada",
                "y": "Escamosa",
                "s": "Lisa"
            }
        ),
        "cap-color": (
            "Cor do chapéu",
            {
                "n": "Marrom",
                "b": "Bege",
                "c": "Canela",
                "g": "Cinza",
                "r": "Verde",
                "p": "Rosa",
                "u": "Roxo",
                "e": "Vermelho",
                "w": "Branco",
                "y": "Amarelo"
            }
        ),
        "bruises": (
            "Presença de machucados",
            {"t": "Sim", "f": "Não"}
        ),
        "odor": (
            "Odor",
            {
                "a": "Amêndoa",
                "l": "Anis",
                "c": "Creosoto",
                "y": "Peixe",
                "f": "Desagradável",
                "m": "Mofo",
                "n": "Sem odor",
                "p": "Pungente",
                "s": "Picante"
            }
        ),
        "gill-attachment": (
            "Fixação das lamelas",
            {
                "a": "Aderentes",
                "d": "Descendentes",
                "f": "Livres",
                "n": "Entalhadas"
            }
        ),
        "gill-spacing": (
            "Espaçamento das lamelas",
            {
                "c": "Próximas",
                "w": "Espaçadas",
                "d": "Distantes"
            }
        ),
        "gill-size": (
            "Tamanho das lamelas",
            {"b": "Largas", "n": "Estreitas"}
        ),
        "gill-color": (
            "Cor das lamelas",
            {
                "k": "Preto",
                "n": "Marrom",
                "b": "Bege",
                "h": "Chocolate",
                "g": "Cinza",
                "r": "Verde",
                "o": "Laranja",
                "p": "Rosa",
                "u": "Roxo",
                "e": "Vermelho",
                "w": "Branco",
                "y": "Amarelo"
            }
        ),
        "stalk-shape": (
            "Formato do caule",
            {"e": "Alargado", "t": "Afilado"}
        ),
        "stalk-root": (
            "Raiz do caule",
            {
                "b": "Bulbosa",
                "c": "Em forma de clava",
                "u": "Em forma de taça",
                "e": "Uniforme",
                "z": "Rizomorfa",
                "r": "Enraizada",
                "?": "Desconhecida",
                "unknown": "Desconhecida",
                "desconhecido": "Desconhecida"
            }
        ),
        "ring-number": (
            "Quantidade de anéis",
            {"n": "Nenhum", "o": "Um", "t": "Dois"}
        ),
        "ring-type": (
            "Tipo de anel",
            {
                "c": "Teia",
                "e": "Evanescente",
                "f": "Alargado",
                "l": "Grande",
                "n": "Nenhum",
                "p": "Pendente",
                "s": "Bainha",
                "z": "Zona"
            }
        ),
        "population": (
            "População",
            {
                "a": "Abundante",
                "c": "Agrupada",
                "n": "Numerosa",
                "s": "Dispersa",
                "v": "Várias",
                "y": "Solitária"
            }
        ),
        "habitat": (
            "Habitat",
            {
                "g": "Gramado",
                "l": "Folhas",
                "m": "Prado",
                "p": "Caminhos",
                "u": "Área urbana",
                "w": "Resíduos",
                "d": "Floresta"
            }
        )
    }

    cores_caule = {
        "n": "Marrom",
        "b": "Bege",
        "c": "Canela",
        "g": "Cinza",
        "o": "Laranja",
        "p": "Rosa",
        "e": "Vermelho",
        "w": "Branco",
        "y": "Amarelo"
    }

    superficies_caule = {
        "f": "Fibrosa",
        "y": "Escamosa",
        "k": "Sedosa",
        "s": "Lisa"
    }

    traducoes.update({
        "stalk-surface-above-ring": (
            "Superfície acima do anel",
            superficies_caule
        ),
        "stalk-surface-below-ring": (
            "Superfície abaixo do anel",
            superficies_caule
        ),
        "stalk-color-above-ring": (
            "Cor do caule acima do anel",
            cores_caule
        ),
        "stalk-color-below-ring": (
            "Cor do caule abaixo do anel",
            cores_caule
        ),
        "veil-color": (
            "Cor do véu",
            {
                "n": "Marrom",
                "o": "Laranja",
                "w": "Branco",
                "y": "Amarelo"
            }
        ),
        "spore-print-color": (
            "Cor da impressão dos esporos",
            {
                "k": "Preto",
                "n": "Marrom",
                "b": "Bege",
                "h": "Chocolate",
                "r": "Verde",
                "o": "Laranja",
                "u": "Roxo",
                "w": "Branco",
                "y": "Amarelo"
            }
        )
    })

    def traduzir_amostra(amostra):

        caracteristicas = {}

        for coluna in amostra.columns:

            if amostra.iloc[0][coluna] != 1 or "_" not in coluna:
                continue

            atributo, codigo = coluna.split("_", 1)

            if atributo in traducoes:

                titulo, valores = traducoes[atributo]

                caracteristicas[titulo] = (
                    valores.get(codigo, codigo)
                )

            else:

                caracteristicas[atributo] = codigo

        return caracteristicas

    # ======================================
    # ESTADO DA SESSÃO
    # ======================================

    if "historico_classificacoes" not in st.session_state:

        st.session_state.historico_classificacoes = []

    if "registro_demo" not in st.session_state:

        st.session_state.registro_demo = 1

    if "resultado_demo" not in st.session_state:

        st.session_state.resultado_demo = None

    def selecionar_aleatorio():

        st.session_state.registro_demo = random.randint(
            1, len(X_test)
        )

        st.session_state.resultado_demo = None

    def limpar_resultado():

        st.session_state.resultado_demo = None

    # ======================================
    # SELEÇÃO DA AMOSTRA
    # ======================================

    st.subheader("Configuração da classificação")

    c1, c2, c3 = st.columns([2, 2, 1])

    with c1:

        nome = st.selectbox(
            "Modelo de classificação",
            [
                "Decision Tree",
                "Random Forest",
                "Comparar os dois modelos"
            ],
            on_change=limpar_resultado
        )

    with c2:

        registro = st.number_input(
            "Registro de teste",
            min_value=1,
            max_value=len(X_test),
            step=1,
            key="registro_demo",
            on_change=limpar_resultado
        )

    with c3:

        st.write("Amostra")

        st.button(
            "🎲 Aleatório",
            on_click=selecionar_aleatorio,
            width="stretch"
        )

    amostra = X_test.iloc[[registro - 1]]

    caracteristicas = traduzir_amostra(amostra)

    # ======================================
    # CARACTERÍSTICAS DA AMOSTRA
    # ======================================

    st.subheader("Características da amostra")

    principais = [
        "Formato do chapéu",
        "Cor do chapéu",
        "Superfície do chapéu",
        "Odor",
        "Presença de machucados",
        "Tamanho das lamelas"
    ]

    for inicio in range(0, len(principais), 3):

        colunas = st.columns(3)

        for coluna, atributo in zip(
            colunas,
            principais[inicio:inicio + 3]
        ):

            with coluna:

                with st.container(border=True):

                    st.caption(atributo)

                    st.markdown(
                        f"**{caracteristicas.get(atributo, 'Não informado')}**"
                    )

    with st.expander("Visualizar todas as características"):

        tabela = pd.DataFrame(
            list(caracteristicas.items()),
            columns=["Característica", "Descrição"]
        )

        st.dataframe(
            tabela,
            hide_index=True,
            width="stretch"
        )

    # ======================================
    # EXECUÇÃO DOS MODELOS
    # ======================================

    if st.button(
        "Executar classificação",
        type="primary",
        width="stretch"
    ):

        real = int(y_test.iloc[registro - 1])

        selecionados = (
            list(modelos.keys())
            if nome == "Comparar os dois modelos"
            else [nome]
        )

        resultados = []

        for nome_modelo in selecionados:

            modelo = modelos[nome_modelo]

            previsao = int(
                modelo.predict(amostra)[0]
            )

            probabilidades = dict(
                zip(
                    modelo.classes_,
                    modelo.predict_proba(amostra)[0]
                )
            )

            resultado = {
                "modelo": nome_modelo,
                "real": real,
                "previsao": previsao,
                "prob_comestivel": float(
                    probabilidades.get(0, 0)
                ),
                "prob_venenoso": float(
                    probabilidades.get(1, 0)
                ),
                "acerto": previsao == real
            }

            resultados.append(resultado)

            st.session_state.historico_classificacoes.append({
                "Horário": datetime.now().strftime("%H:%M:%S"),
                "Registro": registro,
                "Modelo": nome_modelo,
                "Classe real": classes[real],
                "Classe prevista": classes[previsao],
                "Resultado": (
                    "Acerto"
                    if previsao == real
                    else "Erro"
                )
            })

        st.session_state.resultado_demo = {
            "registro": registro,
            "resultados": resultados
        }

    # ======================================
    # RESULTADOS DA CLASSIFICAÇÃO
    # ======================================

    resultado_salvo = st.session_state.resultado_demo

    if resultado_salvo is not None:

        st.divider()

        st.subheader("Resultado da classificação")

        st.caption(
            f"Registro analisado: {resultado_salvo['registro']}"
        )

        resultados = resultado_salvo["resultados"]

        colunas = st.columns(len(resultados))

        for coluna, resultado in zip(
            colunas, resultados
        ):

            with coluna:

                with st.container(border=True):

                    st.markdown(
                        f"### {resultado['modelo']}"
                    )

                    previsao = resultado["previsao"]

                    cor = (
                        VERDE if previsao == 0
                        else VERMELHO
                    )

                    st.caption("Classe prevista")

                    st.markdown(
                        f"""
                        <h2 style="color:{cor};">
                            {classes[previsao]}
                        </h2>
                        """,
                        unsafe_allow_html=True
                    )

                    st.write(
                        "Classe real:",
                        classes[resultado["real"]]
                    )

                    if resultado["acerto"]:

                        st.success(
                            "Classificação correta"
                        )

                    else:

                        st.error(
                            "Classificação incorreta"
                        )

                    st.markdown(
                        "**Probabilidades estimadas**"
                    )

                    p_comestivel = resultado[
                        "prob_comestivel"
                    ]

                    p_venenoso = resultado[
                        "prob_venenoso"
                    ]

                    fig = go.Figure()

                    fig.add_trace(go.Bar(
                        x=[p_comestivel * 100],
                        y=["Estimativa"],
                        orientation="h",
                        name="Comestível",
                        marker_color=VERDE,
                        hovertemplate="%{x:.2f}%<extra></extra>"
                    ))

                    fig.add_trace(go.Bar(
                        x=[p_venenoso * 100],
                        y=["Estimativa"],
                        orientation="h",
                        name="Venenoso",
                        marker_color=VERMELHO,
                        hovertemplate="%{x:.2f}%<extra></extra>"
                    ))

                    fig = estilizar_grafico(fig, 160)

                    fig.update_layout(
                        barmode="stack"
                    )

                    fig.update_xaxes(
                        range=[0, 100],
                        ticksuffix="%"
                    )

                    fig.update_yaxes(
                        visible=False
                    )

                    exibir_grafico(fig)

                    a, b = st.columns(2)

                    a.metric(
                        "Comestível",
                        formatar_percentual(
                            p_comestivel
                        )
                    )

                    b.metric(
                        "Venenoso",
                        formatar_percentual(
                            p_venenoso
                        )
                    )

        st.caption(
            "As probabilidades são estimativas dos "
            "modelos e não representam garantia "
            "de segurança alimentar."
        )

        with st.expander(
            "Visualizar atributos técnicos (One-Hot Encoding)"
        ):

            ativos = amostra.T

            ativos.columns = ["Valor"]

            ativos = ativos[
                ativos["Valor"] == 1
            ]

            st.dataframe(
                ativos,
                width="stretch"
            )

        with st.expander(
            "Visualizar todos os atributos codificados"
        ):

            st.dataframe(
                amostra.T,
                width="stretch"
            )

    # ======================================
    # HISTÓRICO DE CLASSIFICAÇÕES
    # ======================================

    st.divider()

    st.subheader("Histórico de classificações")

    historico = pd.DataFrame(
        st.session_state.historico_classificacoes
    )

    if historico.empty:

        st.info(
            "Nenhuma classificação realizada nesta sessão."
        )

    else:

        total = len(historico)

        acertos = (
            historico["Resultado"] == "Acerto"
        ).sum()

        erros = total - acertos

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Classificações", total)

        c2.metric("Acertos", int(acertos))

        c3.metric("Erros", int(erros))

        c4.metric(
            "Taxa de acertos",
            formatar_percentual(acertos / total)
        )

        st.dataframe(
            historico.iloc[::-1],
            hide_index=True,
            width="stretch"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.download_button(
                "Exportar histórico CSV",
                historico.to_csv(index=False).encode("utf-8-sig"),
                "historico_classificacoes.csv",
                "text/csv",
                width="stretch"
            )

        with c2:

            if st.button(
                "Limpar histórico",
                width="stretch"
            ):

                st.session_state.historico_classificacoes = []

                st.rerun()

        st.caption(
            "O histórico é temporário e permanece "
            "disponível durante a sessão atual."
        )



# ==========================================
# METODOLOGIA CRISP-DM
# ==========================================

elif pagina == "Metodologia":

    cabecalho(
        "Metodologia CRISP-DM",
        "Etapas do desenvolvimento, resultados e limitações do projeto."
    )

    st.subheader("Etapas do projeto")
    etapas = [
        ("01 · Entendimento do negócio", "Definir a pergunta de pesquisa: é possível classificar os registros de cogumelos da base como comestíveis ou venenosos a partir de suas características?"),
        ("02 · Entendimento dos dados", f"Explorar os {formatar_numero(len(df))} registros da base Mushroom, analisar a distribuição das classes e investigar relações com odor e cor do chapéu."),
        ("03 · Preparação dos dados", "Tratar valores ausentes, remover a coluna constante veil-type, codificar os atributos com One-Hot Encoding e separar os dados em treinamento (80%) e teste (20%)."),
        ("04 · Modelagem", "Treinar os algoritmos Decision Tree e Random Forest para a classificação binária."),
        ("05 · Avaliação", "Comparar acurácia, precisão, recall, F1-Score, matrizes de confusão e resultados de validação cruzada."),
        ("06 · Implantação", "Disponibilizar os resultados e a demonstração acadêmica em um dashboard Streamlit, com código versionado no GitHub.")
    ]

    for inicio in range(0, len(etapas), 2):
        for coluna, (titulo, descricao) in zip(st.columns(2), etapas[inicio:inicio + 2]):
            with coluna:
                with st.container(border=True):
                    st.markdown(f"#### {titulo}")
                    st.write(descricao)

    st.divider()
    st.subheader("Resultados e recomendação")
    exibir_grafico(grafico_modelos())

    ranking = avaliacao.sort_values(
        ["falsos_negativos", "f1_score", "acuracia"],
        ascending=[True, False, False]
    )
    melhor = ranking.iloc[0]
    empatados = ranking[
        (ranking["falsos_negativos"] == melhor["falsos_negativos"]) &
        (ranking["f1_score"] == melhor["f1_score"]) &
        (ranking["acuracia"] == melhor["acuracia"])
    ]
    recomendado = (
        "Decision Tree" if "Decision Tree" in empatados["modelo"].values
        else melhor["modelo"]
    )
    escolhido = empatados[empatados["modelo"] == recomendado].iloc[0]

    with st.container(border=True):
        st.markdown(f"### Modelo recomendado: {recomendado}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Acurácia no teste", formatar_percentual(escolhido["acuracia"]))
        c2.metric("F1-Score", formatar_percentual(escolhido["f1_score"]))
        c3.metric("Falsos negativos", int(escolhido["falsos_negativos"]))
        if len(empatados) > 1 and recomendado == "Decision Tree":
            st.write("Os modelos empataram nos critérios de seleção. A árvore de decisão é recomendada para fins acadêmicos por sua interpretabilidade e facilidade de visualização.")
        else:
            st.write("A seleção prioriza menos falsos negativos no teste, seguida de maior F1-Score e acurácia.")
        st.caption("Recomendação restrita ao experimento; a validação cruzada também deve ser considerada na comparação.")

    st.subheader("Conclusão")
    st.write(
        f"Neste conjunto de dados, a melhor acurácia no teste foi de "
        f"{formatar_percentual(avaliacao['acuracia'].max())}. "
        "Os resultados demonstram que os modelos conseguem aprender padrões "
        "associados às classes da base estudada. Isso não comprova desempenho "
        "equivalente em espécies ou amostras externas."
    )

    st.subheader("Limitações do estudo")
    st.markdown("""
- A análise está restrita à base Mushroom utilizada no projeto.
- Os resultados dependem da qualidade dos dados e da preparação dos atributos.
- É necessário verificar possíveis vazamentos de dados e avaliar a generalização em bases independentes.
- As probabilidades dos modelos não são garantias de segurança alimentar.
    """)
    st.warning("Projeto exclusivamente acadêmico. Nunca utilize o sistema para decidir se um cogumelo real pode ser consumido.")
    st.markdown("[Base Mushroom — UCI](https://archive.ics.uci.edu/dataset/73/mushroom) · [Repositório do projeto](https://github.com/schoeffelvini/Projeto-N3-Mushroom)")
