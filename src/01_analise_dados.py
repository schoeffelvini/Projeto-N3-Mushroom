
from ucimlrepo import fetch_ucirepo
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Diretório principal do projeto
BASE_DIR = Path(__file__).resolve().parent.parent

# Importar a base de dados Mushroom
mushroom = fetch_ucirepo(id=73)

# Separar atributos e variável-alvo
X = mushroom.data.features
y = mushroom.data.targets

# Unificar os dados
df = pd.concat([X, y], axis=1)

# Salvar a base de dados
df.to_csv(BASE_DIR / "data" / "mushroom.csv", index=False)

# Informações iniciais
print("\n=== BASE DE DADOS MUSHROOM ===")
print(f"Quantidade de registros: {df.shape[0]}")
print(f"Quantidade de colunas: {df.shape[1]}")

print("\n=== PRIMEIROS REGISTROS ===")
print(df.head())

print("\n=== INFORMAÇÕES DAS COLUNAS ===")
df.info()

print("\n=== VALORES AUSENTES ===")
print(df.isnull().sum())

print("\n=== REGISTROS DUPLICADOS ===")
print(df.duplicated().sum())

print("\n=== DISTRIBUIÇÃO DAS CLASSES ===")
print(y.value_counts())

print("\nBase de dados salva com sucesso!")


# ==========================================
# ANÁLISE EXPLORATÓRIA DOS DADOS (EDA)
# ==========================================


# Configuração visual
sns.set_theme(style="whitegrid")

CORES = {
    "Comestível": "#2E8B57",
    "Venenoso": "#D9534F"
}

PASTA_GRAFICOS = BASE_DIR / "graficos"
PASTA_GRAFICOS.mkdir(exist_ok=True)

# Criar uma cópia para visualização
df_eda = df.copy()

df_eda["classificacao"] = df_eda["poisonous"].map({
    "e": "Comestível",
    "p": "Venenoso"
})

# Traduzir os códigos de odor
df_eda["odor"] = df_eda["odor"].map({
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

# Traduzir as cores do chapéu
df_eda["cap-color"] = df_eda["cap-color"].map({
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

# ==========================================
# GRÁFICO 1 - DISTRIBUIÇÃO DAS CLASSES
# ==========================================

plt.figure(figsize=(9, 6))

ax = sns.countplot(
    data=df_eda,
    x="classificacao",
    hue="classificacao",
    palette=CORES,
    order=["Comestível", "Venenoso"],
    legend=False
)

for container in ax.containers:
    ax.bar_label(container, padding=5)

plt.title(
    "As classes apresentam uma distribuição equilibrada",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Classificação")
plt.ylabel("Quantidade de cogumelos")
plt.ylim(0, 4800)

plt.tight_layout()
plt.savefig(
    PASTA_GRAFICOS / "01_distribuicao_classes.png",
    dpi=300
)
plt.close()

# ==========================================
# GRÁFICO 2 - ODOR E CLASSIFICAÇÃO
# ==========================================

plt.figure(figsize=(13, 7))

sns.countplot(
    data=df_eda,
    x="odor",
    hue="classificacao",
    hue_order=["Comestível", "Venenoso"],
    palette=CORES
)

plt.title(
    "Relação entre odor e classificação dos cogumelos",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Tipo de odor")
plt.ylabel("Quantidade de cogumelos")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Classificação")

plt.tight_layout()
plt.savefig(
    PASTA_GRAFICOS / "02_odor_classificacao.png",
    dpi=300
)
plt.close()

# ==========================================
# GRÁFICO 3 - COR DO CHAPÉU
# ==========================================

plt.figure(figsize=(13, 7))

sns.countplot(
    data=df_eda,
    x="cap-color",
    hue="classificacao",
    hue_order=["Comestível", "Venenoso"],
    palette=CORES
)

plt.title(
    "Relação entre a cor do chapéu e a classificação",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Cor do chapéu")
plt.ylabel("Quantidade de cogumelos")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Classificação")

plt.tight_layout()
plt.savefig(
    PASTA_GRAFICOS / "03_cor_chapeu_classificacao.png",
    dpi=300
)
plt.close()

print("\n=== ANÁLISE EXPLORATÓRIA ===")

print("\nDistribuição por odor:")
print(pd.crosstab(
    df_eda["odor"],
    df_eda["classificacao"]
))

print("\nDistribuição por cor do chapéu:")
print(pd.crosstab(
    df_eda["cap-color"],
    df_eda["classificacao"]
))

print("\nGráficos gerados com sucesso!")
print(f"Local: {PASTA_GRAFICOS}")
