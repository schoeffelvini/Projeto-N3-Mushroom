
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# ==========================================
# CONFIGURAÇÃO DOS DIRETÓRIOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PASTA_DATA = BASE_DIR / "data"
PASTA_MODELOS = BASE_DIR / "modelos"

PASTA_MODELOS.mkdir(exist_ok=True)

# ==========================================
# CARREGAMENTO DOS DADOS
# ==========================================

df = pd.read_csv(PASTA_DATA / "mushroom.csv")

print("\n=== PREPARAÇÃO DOS DADOS ===")

print(f"Registros iniciais: {df.shape[0]}")
print(f"Colunas iniciais: {df.shape[1]}")

# ==========================================
# TRATAMENTO DE VALORES AUSENTES
# ==========================================

df = df.replace("?", pd.NA)

print("\nValores ausentes antes do tratamento:")
print(df.isnull().sum().sum())

df["stalk-root"] = df["stalk-root"].fillna(
    "desconhecido"
)

print("\nValores ausentes após o tratamento:")
print(df.isnull().sum().sum())

# ==========================================
# REMOÇÃO DE DUPLICATAS
# ==========================================

duplicados = df.duplicated().sum()

df = df.drop_duplicates()

print(f"\nDuplicatas removidas: {duplicados}")

# ==========================================
# SEPARAÇÃO DOS ATRIBUTOS E CLASSES
# ==========================================

X = df.drop(columns=["poisonous"])

y = df["poisonous"].map({
    "e": 0,
    "p": 1
})

# ==========================================
# SEPARAÇÃO TREINO E TESTE
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# REMOÇÃO DE COLUNAS CONSTANTES
# ==========================================

colunas_constantes = [
    coluna
    for coluna in X_train.columns
    if X_train[coluna].nunique() <= 1
]

X_train = X_train.drop(columns=colunas_constantes)
X_test = X_test.drop(columns=colunas_constantes)

print("\nColunas constantes removidas:")
print(colunas_constantes)

# ==========================================
# ONE-HOT ENCODING
# ==========================================

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

# Aprender categorias somente com o treino
X_train_encoded = encoder.fit_transform(X_train)

# Aplicar a mesma transformação ao teste
X_test_encoded = encoder.transform(X_test)

nomes_colunas = encoder.get_feature_names_out(
    X_train.columns
)

X_train_encoded = pd.DataFrame(
    X_train_encoded,
    columns=nomes_colunas
)

X_test_encoded = pd.DataFrame(
    X_test_encoded,
    columns=nomes_colunas
)

# ==========================================
# SALVAR OS DADOS PREPARADOS
# ==========================================

X_train_encoded.to_csv(
    PASTA_DATA / "X_train.csv",
    index=False
)

X_test_encoded.to_csv(
    PASTA_DATA / "X_test.csv",
    index=False
)

y_train.to_csv(
    PASTA_DATA / "y_train.csv",
    index=False
)

y_test.to_csv(
    PASTA_DATA / "y_test.csv",
    index=False
)

# Salvar o encoder
joblib.dump(
    encoder,
    PASTA_MODELOS / "encoder.pkl"
)

# Salvar informações do pré-processamento
joblib.dump(
    {
        "colunas_removidas": colunas_constantes,
        "atributos": X_train.columns.tolist()
    },
    PASTA_MODELOS / "preprocessamento.pkl"
)

# ==========================================
# RESULTADOS
# ==========================================

print("\n=== RESULTADOS DA PREPARAÇÃO ===")

print(f"Total de registros: {len(df)}")

print(f"Atributos antes do encoding: {X_train.shape[1]}")

print(f"Atributos após o encoding: {X_train_encoded.shape[1]}")

print(f"Registros de treinamento: {len(X_train_encoded)}")

print(f"Registros de teste: {len(X_test_encoded)}")

print("\nDistribuição das classes no treinamento:")
print(y_train.value_counts())

print("\nDistribuição das classes no teste:")
print(y_test.value_counts())

print("\nPreparação concluída com sucesso!")
