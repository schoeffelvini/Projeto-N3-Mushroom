
from pathlib import Path
from time import perf_counter

import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)

# ==========================================
# CONFIGURAÇÃO DOS DIRETÓRIOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PASTA_DATA = BASE_DIR / "data"
PASTA_MODELOS = BASE_DIR / "modelos"

PASTA_MODELOS.mkdir(exist_ok=True)

# ==========================================
# CARREGAMENTO DOS DADOS DE TREINAMENTO
# ==========================================

X_train = pd.read_csv(
    PASTA_DATA / "X_train.csv"
)

y_train = pd.read_csv(
    PASTA_DATA / "y_train.csv"
)["poisonous"]

print("\n=== MODELAGEM DOS DADOS ===")

print(f"Registros de treinamento: {len(X_train)}")
print(f"Quantidade de atributos: {X_train.shape[1]}")

# ==========================================
# CONFIGURAÇÃO DA VALIDAÇÃO CRUZADA
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

metricas = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

# ==========================================
# CONFIGURAÇÃO DOS MODELOS
# ==========================================

modelos = {
    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        random_state=42,
        n_jobs=-1
    )
}

nomes_arquivos = {
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl"
}

resultados = []

# ==========================================
# VALIDAÇÃO E TREINAMENTO
# ==========================================

for nome, modelo in modelos.items():

    print(f"\n{'=' * 45}")
    print(f"MODELO: {nome}")
    print("=" * 45)

    # Validação cruzada
    print("\nExecutando validação cruzada...")

    scores = cross_validate(
        modelo,
        X_train,
        y_train,
        cv=cv,
        scoring=metricas
    )

    acuracia = scores["test_accuracy"].mean()
    precisao = scores["test_precision"].mean()
    recall = scores["test_recall"].mean()
    f1 = scores["test_f1"].mean()

    desvio = scores["test_accuracy"].std()

    print(f"Acurácia média: {acuracia:.4%}")
    print(f"Precisão média: {precisao:.4%}")
    print(f"Recall médio: {recall:.4%}")
    print(f"F1-Score médio: {f1:.4%}")
    print(f"Desvio padrão: {desvio:.4%}")

    # Treinamento final
    print("\nTreinando modelo final...")

    inicio = perf_counter()

    modelo.fit(X_train, y_train)

    tempo = perf_counter() - inicio

    print(f"Tempo de treinamento: {tempo:.4f} segundos")

    # Salvar modelo treinado
    caminho = PASTA_MODELOS / nomes_arquivos[nome]

    joblib.dump(modelo, caminho)

    print(f"Modelo salvo em: {caminho.name}")

    # Armazenar resultados
    resultados.append({
        "modelo": nome,
        "acuracia_cv": acuracia,
        "precisao_cv": precisao,
        "recall_cv": recall,
        "f1_cv": f1,
        "desvio_padrao": desvio,
        "tempo_treinamento": tempo
    })

# ==========================================
# SALVAR RESULTADOS DA VALIDAÇÃO
# ==========================================

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    PASTA_DATA / "resultados_validacao.csv",
    index=False
)

print("\n=== COMPARAÇÃO DOS MODELOS ===")

print(df_resultados.to_string(index=False))

print("\nTreinamento concluído com sucesso!")
