# goa_wine_custom.py
#
# Seleção de atributos na base Red Wine Quality
# usando uma implementação própria do Grasshopper Optimization Algorithm (GOA).
#
# CSV esperado:
#   - "winequality-red.csv" na mesma pasta
#   - separador: vírgula (",")
#
# MODO ATUAL: configuração leve para desenvolvimento (rápida).
# PARA TESTES REAIS: veja os comentários marcados ao longo do código.

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


# Peso da acurácia na função objetivo (resto vai para o nº de atributos)
ALPHA = 0.9


def make_classifier():
    """
    Classificador base: pipeline (padronização + RandomForest).

    MODO DEV (rápido):
      - poucas árvores (n_estimators=50)
      - profundidade limitada (max_depth=10)

    PARA TESTES REAIS:
      - aumente n_estimators (ex.: 100 ou 200)
      - opcional: remover ou aumentar max_depth
    """
    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=50,    # MODO DEV
            max_depth=10,       # MODO DEV
            random_state=42,
            n_jobs=-1,
        ),
    )
    return clf


def make_objective(X_train, X_val, y_train, y_val, alpha=ALPHA):
    """
    Cria a função de fitness que o GOA vai minimizar.

    Representação da solução:
      - vetor contínuo em [0,1]^d
      - limiar 0.5 para gerar máscara booleana de atributos

    Avaliação (MODO DEV):
      - usa um único holdout fixo (train/val)
      - a cada chamada:
          1) seleciona colunas pelo mask
          2) treina o classificador no train
          3) mede acurácia no val

    PARA TESTES REAIS:
      - se quiser algo mais robusto, pode trocar o holdout por uma
        validação cruzada k-fold dentro desta função (voltar a usar cross_val_score).
    """

    n_features = X_train.shape[1]

    def objective(solution):
        sol = np.asarray(solution, dtype=float)

        # 1) Máscara booleana
        mask = sol > 0.5

        # Garante pelo menos 1 atributo
        if mask.sum() == 0:
            idx_max = np.argmax(sol)
            mask[idx_max] = True

        Xtr_sel = X_train[:, mask]
        Xval_sel = X_val[:, mask]

        # 2) Treina e avalia no holdout
        clf = make_classifier()
        clf.fit(Xtr_sel, y_train)
        acc = clf.score(Xval_sel, y_val)
        error = 1.0 - acc

        # 3) Fração de atributos usados
        feat_ratio = mask.sum() / n_features

        # 4) Função objetivo: combina erro + nº de atributos
        fitness = alpha * error + (1.0 - alpha) * feat_ratio
        return fitness

    return objective


def goa_optimize(
    obj_func,
    dim,
    lb=0.0,
    ub=1.0,
    epoch=50,      # MODO DEV: poucas iterações
    pop_size=15,   # MODO DEV: população menor
    c_max=1.0,
    c_min=0.00004,
    f=0.5,
    l=1.5,
    seed=42,
):
    """
    Implementação simples do GOA contínuo em [lb, ub]^dim.

    MODO DEV:
      - epoch=50, pop_size=15 → bem mais leve.

    PARA TESTES REAIS:
      - aumentar epoch (ex.: 150–200)
      - aumentar pop_size (ex.: 25–30)
      - sabendo que o custo cresce aproximadamente com (epoch * pop_size).
    """

    rng = np.random.default_rng(seed)

    lb_vec = np.full(dim, lb, dtype=float)
    ub_vec = np.full(dim, ub, dtype=float)

    # 1) População inicial uniforme
    pop = rng.uniform(lb, ub, size=(pop_size, dim))

    # 2) Avaliar população inicial
    fitness = np.array([obj_func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best_pos = pop[best_idx].copy()
    best_fit = fitness[best_idx]

    for t in range(epoch):
        if epoch > 1:
            c = c_max - (c_max - c_min) * (t / (epoch - 1))
        else:
            c = c_min

        new_pop = np.empty_like(pop)

        for i in range(pop_size):
            Xi = pop[i]
            S = np.zeros(dim, dtype=float)

            for j in range(pop_size):
                if i == j:
                    continue

                Xj = pop[j]
                d_vec = Xj - Xi
                dist = np.linalg.norm(d_vec) + 1e-12

                e_ij = d_vec / dist
                r_ij = dist

                s_val = f * np.exp(-r_ij / l) - np.exp(-r_ij)
                S += s_val * e_ij

            X_new = c * S + best_pos
            X_new = np.clip(X_new, lb_vec, ub_vec)

            new_pop[i] = X_new

        pop = new_pop

        fitness = np.array([obj_func(ind) for ind in pop])
        curr_best_idx = np.argmin(fitness)

        if fitness[curr_best_idx] < best_fit:
            best_fit = fitness[curr_best_idx]
            best_pos = pop[curr_best_idx].copy()

        # LOG SIMPLES pra você ver que está rodando
        if (t + 1) % 10 == 0 or t == 0:
            print(f"[Iter {t+1}/{epoch}] best_fit = {best_fit:.6f}")

    return best_pos, best_fit


def main():
    # 1. Carregar dataset
    df = pd.read_csv("winequality-red.csv")

    X = df.drop(columns=["quality"]).values
    y = df["quality"].values
    feature_names = df.drop(columns=["quality"]).columns.to_numpy()
    n_samples, n_features = X.shape

    print("Número de amostras:", n_samples)
    print("Número de atributos:", n_features)
    print("Atributos:", feature_names)
    print("Valores únicos de quality (classes):", np.unique(y))
    print()

    # 2. Holdout fixo para a função objetivo
    # MODO DEV:
    #   - test_size=0.3
    #   - stratify=y para manter a distribuição de classes
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    # 3. Baseline com todos os atributos (usando CV leve)
    clf_full = make_classifier()
    base_scores = cross_val_score(clf_full, X, y, cv=3, scoring="accuracy")
    # PARA TESTES REAIS: você pode usar cv=5 aqui.
    base_acc = base_scores.mean()

    print("Baseline (todos os atributos)")
    print("  Acurácias em cada fold (cv=3):", base_scores)
    print("  Acurácia média:", base_acc)
    print()

    # 4. Função objetivo baseada no holdout
    obj_func = make_objective(X_train, X_val, y_train, y_val, alpha=ALPHA)

    # 5. Rodar GOA
    best_pos, best_fit = goa_optimize(
        obj_func=obj_func,
        dim=n_features,
        lb=0.0,
        ub=1.0,
        # PARA TESTES REAIS, se quiser, pode chamar assim:
        # best_pos, best_fit = goa_optimize(
        #     obj_func=obj_func,
        #     dim=n_features,
        #     lb=0.0,
        #     ub=1.0,
        #     epoch=200,
        #     pop_size=30,
        #     seed=42,
        # )
    )

    # 6. Interpretar solução
    mask = best_pos > 0.5
    if mask.sum() == 0:
        idx_max = np.argmax(best_pos)
        mask[idx_max] = True

    selected_indices = np.where(mask)[0]
    selected_features = feature_names[mask]

    print("\nMelhor fitness encontrado:", best_fit)
    print("Número de atributos selecionados:", len(selected_indices))
    print("Índices dos atributos selecionados:", selected_indices)
    print("Nomes dos atributos selecionados:", selected_features)

    # 7. Avaliar acurácia usando somente os atributos selecionados (no mesmo holdout)
    Xtr_sel = X_train[:, mask]
    Xval_sel = X_val[:, mask]

    clf_sub = make_classifier()
    clf_sub.fit(Xtr_sel, y_train)
    sel_acc = clf_sub.score(Xval_sel, y_val)

    print()
    print("Acurácia média com TODOS os atributos   (cv=3):", base_acc)
    print("Acurácia no holdout com SUBCONJUNTO    :", sel_acc)


if __name__ == "__main__":
    main()
