# baseline_red_wine.py

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


def main():
    # 1. Carregar o CSV do vinho tinto (UCI/Kaggle)
    df = pd.read_csv("winequality-red.csv")

    print("Colunas do dataset:", df.columns.tolist())
    print("Primeiras linhas:")
    print(df.head(), "\n")

    # 2. Separar atributos (X) e alvo (y)
    X = df.drop(columns=["quality"]).values
    y = df["quality"].values

    n_samples, n_features = X.shape
    feature_names = df.drop(columns=["quality"]).columns.to_numpy()

    print("Número de amostras:", n_samples)
    print("Número de atributos:", n_features)
    print("Atributos:", feature_names)
    print("Valores únicos de quality (classes):", np.unique(y))
    print()

    # 3. Classificador: normalização + RandomForest (configuração final de testes)
    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=100,   # testes reais: floresta mais robusta, mas ainda leve
            max_depth=10,       # profundidade moderada para controlar custo
            random_state=42,
            n_jobs=-1,
        ),
    )

    # 4. Validação cruzada 5-fold (padrão mais robusto para o relatório)
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")

    print("Acurácias em cada fold (cv=5):", scores)
    print("Acurácia média (baseline, todos atributos):", scores.mean())


if __name__ == "__main__":
    main()
