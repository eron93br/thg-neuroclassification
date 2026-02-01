# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import json
import itertools
import os
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ShuffleSplit, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def load_dataset(dataset, N):
    # NOTE: dataset must be either 'cobre' or 'adhd'
    # N is 90 or 116 (AAL90 or AAL116)
    # load HC data
    ii_c_class0 = np.load(f"assets/{dataset}_oi_{N}_mts0.npz")
    ii_c_class0 = ii_c_class0["data"]
    # load patient data
    ii_c_class1 = np.load(f"assets/{dataset}_oi_{N}_mts1.npz")
    ii_c_class1 = ii_c_class1["data"]

    X = np.vstack((ii_c_class0, ii_c_class1))
    if dataset == "cobre":
        # The values 74 and 71 corresponds the number of HC and SZ instances
        # FIXME: adjust this for your custom dataset logic
        y = np.array([0] * 74 + [1] * 71)
    elif dataset == "adhd":
        # The values 98 and 118 corresponds the number of HC and AD instances
        # FIXME: adjust this for your custom dataset logic
        y = np.array([0] * 98 + [1] * 118)
    else:
        raise ValueError(
            f"Dataset not defined for my analysis: {dataset}. Must be 'cobre' or 'adhd'."
        )

    return X, y


def build_ensemble_model(params_knn, params_svm, params_lr):
    knn = KNeighborsClassifier(**params_knn)
    svm = SVC(
        probability=True, **params_svm
    )  # Set probability=True for SVM to work with VotingClassifier
    lr = LogisticRegression(**params_lr)

    ensemble = VotingClassifier(
        estimators=[("knn", knn), ("svm", svm), ("lr", lr)],
        voting="soft",  # Use 'soft' voting for probabilities
    )
    return ensemble


def get_ensemble_search_space(trial):
    params_knn = {
        "n_neighbors": trial.suggest_categorical("knn_n_neighbors", [3, 5, 7]),
        "metric": trial.suggest_categorical("knn_metric", ["euclidean", "manhattan"]),
        "weights": trial.suggest_categorical("knn_weights", ["uniform", "distance"]),
    }

    kernel = trial.suggest_categorical("svm_kernel", ["rbf", "linear", "poly"])
    params_svm = {
        "C": trial.suggest_float("svm_C", 1e-3, 100.0, log=True),
        "kernel": kernel,
        "gamma": (
            trial.suggest_float("svm_gamma", 1e-4, 10.0, log=True)
            if kernel in ["rbf", "poly"]
            else "scale"
        ),
    }

    params_lr = {
        "penalty": trial.suggest_categorical("lr_penalty", ["l2"]),
        "C": trial.suggest_categorical("lr_C", [0.001, 0.01, 0.1, 1, 10, 100]),
        "solver": "liblinear",
        "max_iter": 2000,
    }

    return params_knn, params_svm, params_lr


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return super(NumpyEncoder, self).default(obj)


def evaluate_ensemble_model(
    X, y, top_k=None, n_trials=30, outer_splits=5, random_state=241
):
    outer_cv = ShuffleSplit(
        n_splits=outer_splits, test_size=0.2, random_state=random_state
    )

    fold_accuracies = []
    fold_precision = []
    fold_recall = []
    fold_f1 = []
    fold_auc = []
    fold_best_params = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X)):
        print(f"\nOuter fold {fold+1}/{outer_splits}")

        X_train_outer, X_test_outer = X[train_idx], X[test_idx]
        y_train_outer, y_test_outer = y[train_idx], y[test_idx]

        # LASSO feature selection perforemd only in outer train
        lasso = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=1.0,
                        max_iter=500,
                        random_state=79,
                    ),
                ),
            ]
        )

        lasso.fit(X_train_outer, y_train_outer)

        coef = lasso.named_steps["clf"].coef_.ravel()
        abs_coef = np.abs(coef)

        if top_k is None:
            selected_features = np.where(coef != 0)[0]
            if len(selected_features) == 0:
                selected_features = np.argsort(abs_coef)[-1:]
        else:
            k = min(top_k, X.shape[1])
            selected_features = np.argsort(abs_coef)[-k:]

        X_train_sel = X_train_outer[:, selected_features]
        X_test_sel = X_test_outer[:, selected_features]

        # Inner Loop (hyperparameter optimization)
        def objective(trial):
            params_knn, params_svm, params_lr = get_ensemble_search_space(trial)
            ensemble = build_ensemble_model(params_knn, params_svm, params_lr)

            score = cross_val_score(
                ensemble,
                X_train_sel,
                y_train_outer,
                cv=3,
                scoring="accuracy",
                n_jobs=-1,
            ).mean()

            return score

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        fold_best_params.append(best_params)

        # Extract best parameters for each model
        params_knn = {
            "n_neighbors": best_params["knn_n_neighbors"],
            "metric": best_params["knn_metric"],
            "weights": best_params["knn_weights"],
        }

        params_svm = {"C": best_params["svm_C"], "kernel": best_params["svm_kernel"]}
        if best_params["svm_kernel"] in ["rbf", "poly"]:
            params_svm["gamma"] = best_params["svm_gamma"]

        params_lr = {
            "penalty": best_params["lr_penalty"],
            "C": best_params["lr_C"],
            "solver": "liblinear",
            "max_iter": 2000,
        }

        # Retrain using optimized hyperparameters
        ensemble = build_ensemble_model(params_knn, params_svm, params_lr)
        ensemble.fit(X_train_sel, y_train_outer)

        # Model Evaluation
        y_pred = ensemble.predict(X_test_sel)

        fold_accuracies.append(accuracy_score(y_test_outer, y_pred))
        fold_precision.append(precision_score(y_test_outer, y_pred))
        fold_recall.append(recall_score(y_test_outer, y_pred))
        fold_f1.append(f1_score(y_test_outer, y_pred))
        fold_auc.append(roc_auc_score(y_test_outer, y_pred))

    return {
        "accuracy": np.array(fold_accuracies),
        "precision": np.array(fold_precision),
        "recall": np.array(fold_recall),
        "f1": np.array(fold_f1),
        "auc": np.array(fold_auc),
        "best_params": fold_best_params,
    }


if __name__ == "__main__":
    ATLAS = [90, 116]
    LASSO_K_VALUES = [None, 8, 16, 24, 32, 43, 48]

    for atlas, k in itertools.product(ATLAS, LASSO_K_VALUES):
        X, y = load_dataset("adhd", atlas)
        print(f"\nRunning nested CV for ensemble with atlas {atlas}, and k {k}")
        results = evaluate_ensemble_model(
            X, y, k, n_trials=30, outer_splits=5, random_state=603
        )
        output_dir = f"Results_ADHD_AAL{atlas}"
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/results_ensemble_atlas_{atlas}_k_{k}.json", "w") as f:
            json.dump(results, f, cls=NumpyEncoder, indent=4)
