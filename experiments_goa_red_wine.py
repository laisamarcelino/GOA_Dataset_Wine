# experiments_goa_red_wine.py
#
# Executa o GOA várias vezes na base Red Wine Quality e salva os resultados
# em um CSV "results_goa_red_wine.csv".
#
# Usa as funções já definidas em goa_wine_custom.py:
#   - ALPHA
#   - make_classifier
#   - make_objective
#   - goa_optimize
#
# MODO DEV: parâmetros leves (poucas execuções, cv=3).
# PARA TESTES REAIS: aumentar N_RUNS, epoch, pop_size e, se quiser, cv=5.

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score

from goa_wine_custom import (
    ALPHA,
    make_classifier,
    make_objective,
    goa_optimize,
)


def run_single(seed: int):
    """
    Executa UMA vez o pipeline:

      1) Carrega o dataset.
      2) Faz split train/val fixo (holdout).
      3) Calcula baseline com todos os atributos (cv=3).
      4) Cria função objetivo com base no holdout.
      5) Roda o GOA com a seed informada.
      6) Decodifica o subconjunto de atributos.
      7) Calcula:
         - acurácia no holdout com subconjunto
         - acurácia em validação cruzada (cv=3) com subconjunto

    Retorna um dicionário com todas as métricas.
    """
    # 1. Carregar dataset
    df = pd.read_csv("winequality-red.csv")

    X = df.drop(columns=["quality"]).values
    y = df["quality"].values
    feature_names = df.drop(columns=["quality"]).columns.to_numpy()
    n_samples, n_features = X.shape

    # 2. Holdout fixo (mesmo split para todas as runs)
    #    random_state fixo para comparabilidade.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    # 3. Baseline com todos os atributos (cv=3)
    clf_full = make_classifier()
    base_scores = cross_val_score(clf_full, X, y, cv=3, scoring="accuracy")
    baseline_cv_acc = base_scores.mean()

    # 4. Função objetivo baseada no holdout
    obj_func = make_objective(X_train, X_val, y_train, y_val, alpha=ALPHA)

    # 5. Rodar GOA (parâmetros leves aqui)
    best_pos, best_fit = goa_optimize(
        obj_func=obj_func,
        dim=n_features,
        lb=0.0,
        ub=1.0,
        # PARA TESTES REAIS: aumentar epoch e pop_size aqui,
        # por exemplo:
        # epoch=200,
        # pop_size=30,
        seed=seed,
    )

    # 6. Interpretar solução (mesma lógica do goa_wine_custom.py)
    mask = best_pos > 0.5
    if mask.sum() == 0:
        idx_max = np.argmax(best_pos)
        mask[idx_max] = True

    selected_indices = np.where(mask)[0]
    selected_features = feature_names[mask]
    n_selected = int(mask.sum())

    # 7. Acurácia com subconjunto no holdout
    Xtr_sel = X_train[:, mask]
    Xval_sel = X_val[:, mask]

    clf_sub = make_classifier()
    clf_sub.fit(Xtr_sel, y_train)
    subset_holdout_acc = clf_sub.score(Xval_sel, y_val)

    # 8. Acurácia com subconjunto em CV (cv=3) - métrica "oficial" pro relatório
    clf_cv = make_classifier()
    subset_cv_scores = cross_val_score(clf_cv, X[:, mask], y, cv=3, scoring="accuracy")
    subset_cv_acc = subset_cv_scores.mean()

    return {
        "seed": seed,
        "n_samples": n_samples,
        "n_features_total": n_features,
        "n_features_selected": n_selected,
        "best_fitness": best_fit,
        "baseline_cv_acc": baseline_cv_acc,
        "subset_holdout_acc": subset_holdout_acc,
        "subset_cv_acc": subset_cv_acc,
        "selected_indices": ",".join(map(str, selected_indices)),
        "selected_features": ",".join(selected_features),
    }


def main():
    # Quantas execuções queremos?
    # MODO DEV: 5–10 execuções.
    # PARA TESTES REAIS: 20, 30 ou mais (depende do tempo disponível).
    N_RUNS = 10

    seeds = list(range(1, N_RUNS + 1))
    results = []

    for s in seeds:
        print(f"\n===== Rodando execução com seed = {s} =====")
        res = run_single(seed=s)
        results.append(res)
        print(
            f"Seed {s}: "
            f"best_fit={res['best_fitness']:.4f}, "
            f"baseline_cv_acc={res['baseline_cv_acc']:.4f}, "
            f"subset_cv_acc={res['subset_cv_acc']:.4f}, "
            f"n_feats_sel={res['n_features_selected']}"
        )

    df_results = pd.DataFrame(results)
    df_results.to_csv("results_goa_red_wine.csv", index=False)

    print("\nResultados salvos em 'results_goa_red_wine.csv'\n")

    print("Resumo das execuções (cv=3):")
    print("  baseline_cv_acc médio     :", df_results["baseline_cv_acc"].mean())
    print("  subset_cv_acc médio       :", df_results["subset_cv_acc"].mean())
    print("  nº médio de atributos sel.:", df_results["n_features_selected"].mean())

    print("\nPrimeiras linhas do CSV:")
    print(df_results.head())


if __name__ == "__main__":
    main()
