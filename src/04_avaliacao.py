
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import plot_tree

# ==========================================
# CONFIGURAÇÃO DOS DIRETÓRIOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PASTA_DATA = BASE_DIR / "data"
PASTA_MODELOS = BASE_DIR / "modelos"
PASTA_GRAFICOS = BASE_DIR / "graficos"

PASTA_GRAFICOS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# CARREGAMENTO DOS DADOS DE TESTE
# ==========================================

X_test = pd.read_csv(
    PASTA_DATA / "X_test.csv"
)

y_test = pd.read_csv(
    PASTA_DATA / "y_test.csv"
)["poisonous"]

print("\n=== AVALIAÇÃO DOS MODELOS ===")

print(f"Registros de teste: {len(X_test)}")

# ==========================================
# CARREGAMENTO DOS MODELOS
# ==========================================

modelos = {
    "Decision Tree": joblib.load(
        PASTA_MODELOS / "decision_tree.pkl"
    ),

    "Random Forest": joblib.load(
        PASTA_MODELOS / "random_forest.pkl"
    )
}

nomes_arquivos = {
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest"
}

resultados = []

# ==========================================
# AVALIAÇÃO INDIVIDUAL DOS MODELOS
# ==========================================

for nome, modelo in modelos.items():

    print(f"\n{'=' * 50}")
    print(f"MODELO: {nome}")
    print("=" * 50)

    # Realizar previsões
    y_pred = modelo.predict(X_test)

    # Calcular métricas
    acuracia = accuracy_score(y_test, y_pred)

    precisao = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    # Matriz de confusão
    matriz = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    vn, fp, fn, vp = matriz.ravel()

    print(f"Acurácia: {acuracia:.4%}")
    print(f"Precisão: {precisao:.4%}")
    print(f"Recall: {recall:.4%}")
    print(f"F1-Score: {f1:.4%}")

    print("\n=== MATRIZ DE CONFUSÃO ===")

    print(matriz)

    print(f"\nVerdadeiros negativos: {vn}")
    print(f"Falsos positivos: {fp}")
    print(f"Falsos negativos: {fn}")
    print(f"Verdadeiros positivos: {vp}")

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO ===")

    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Comestível", "Venenoso"],
        zero_division=0
    ))

    # Salvar resultados
    resultados.append({
        "modelo": nome,
        "acuracia": acuracia,
        "precisao": precisao,
        "recall": recall,
        "f1_score": f1,
        "verdadeiros_negativos": vn,
        "falsos_positivos": fp,
        "falsos_negativos": fn,
        "verdadeiros_positivos": vp,
        "total_acertos": vn + vp,
        "total_erros": fp + fn
    })

    # ======================================
    # GRÁFICO DA MATRIZ DE CONFUSÃO
    # ======================================

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 16},
        xticklabels=[
            "Comestível",
            "Venenoso"
        ],
        yticklabels=[
            "Comestível",
            "Venenoso"
        ]
    )

    plt.title(
        f"Matriz de Confusão - {nome}",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Classificação prevista")
    plt.ylabel("Classificação real")

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS /
        f"matriz_{nomes_arquivos[nome]}.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # IMPORTÂNCIA DOS ATRIBUTOS
    # ======================================

    importancia = pd.DataFrame({
        "atributo": X_test.columns,
        "importancia": modelo.feature_importances_
    })

    importancia = importancia.sort_values(
        by="importancia",
        ascending=False
    )

    importancia.to_csv(
        PASTA_DATA /
        f"importancia_{nomes_arquivos[nome]}.csv",
        index=False
    )

    print("\n=== 10 ATRIBUTOS MAIS IMPORTANTES ===")

    print(
        importancia.head(10).to_string(index=False)
    )

    top10 = importancia.head(10)

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=top10,
        x="importancia",
        y="atributo",
        color="#3979C6"
    )

    plt.title(
        f"10 atributos mais importantes - {nome}",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Importância")
    plt.ylabel("Atributo")

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS /
        f"importancia_{nomes_arquivos[nome]}.png",
        dpi=300
    )

    plt.close()

# ==========================================
# SALVAR RESULTADOS FINAIS
# ==========================================

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    PASTA_DATA / "resultados_avaliacao.csv",
    index=False
)

# ==========================================
# GRÁFICO DE COMPARAÇÃO DOS MODELOS
# ==========================================

df_comparacao = df_resultados.melt(
    id_vars="modelo",
    value_vars=[
        "acuracia",
        "precisao",
        "recall",
        "f1_score"
    ],
    var_name="metrica",
    value_name="resultado"
)

df_comparacao["resultado"] *= 100

df_comparacao["metrica"] = (
    df_comparacao["metrica"].map({
        "acuracia": "Acurácia",
        "precisao": "Precisão",
        "recall": "Recall",
        "f1_score": "F1-Score"
    })
)

plt.figure(figsize=(12, 7))

ax = sns.barplot(
    data=df_comparacao,
    x="metrica",
    y="resultado",
    hue="modelo",
    palette=["#3979C6", "#2E8B57"]
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=4,
        fontsize=9
    )

plt.title(
    "Comparação de desempenho dos modelos",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Métricas")
plt.ylabel("Desempenho (%)")

plt.ylim(0, 110)

plt.legend(
    title="Modelo",
    loc="lower right"
)

plt.tight_layout()

plt.savefig(
    PASTA_GRAFICOS / "comparacao_modelos.png",
    dpi=300
)

plt.close()

# ==========================================
# VISUALIZAÇÃO DA ÁRVORE DE DECISÃO
# ==========================================

decision_tree = modelos["Decision Tree"]

plt.figure(figsize=(24, 12))

plot_tree(
    decision_tree,
    feature_names=X_test.columns.tolist(),
    class_names=["Comestível", "Venenoso"],
    filled=True,
    rounded=True,
    fontsize=9,
    max_depth=3
)

plt.title(
    "Estrutura da Árvore de Decisão",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    PASTA_GRAFICOS / "arvore_decisao.png",
    dpi=300
)

plt.close()

# ==========================================
# RESULTADOS FINAIS
# ==========================================

print("\n=== COMPARAÇÃO FINAL DOS MODELOS ===")

print(df_resultados.to_string(index=False))

print("\n=== ESTRUTURA DA DECISION TREE ===")

print(f"Profundidade: {decision_tree.get_depth()}")
print(f"Número de folhas: {decision_tree.get_n_leaves()}")

print("\nAvaliação concluída com sucesso!")

print(f"Gráficos salvos em: {PASTA_GRAFICOS}")
