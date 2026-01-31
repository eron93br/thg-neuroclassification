# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import numpy as np
import pandas as pd
import itertools
import json
import os
import optuna
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import ShuffleSplit, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.inspection import permutation_importance

RANDOM_STATE = 391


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
    if(dataset=='cobre'):
        # The values 74 and 71 corresponds the number of HC and SZ instances
        # FIXME: adjust this for your custom dataset logic
        y = np.array([0] * 74 + [1] * 71)  
    elif(dataset=='adhd'):
        # The values 98 and 118 corresponds the number of HC and AD instances
        # FIXME: adjust this for your custom dataset logic
        y =  np.array([0]*98 + [1]*118) 
    else:
        raise ValueError(f"Dataset not defined for my analysis: {dataset}. Must be 'cobre' or 'adhd'.")

    return X, y


def build_model(model_name, params):
    if model_name == "LogisticRegression":
        return LogisticRegression(**params)

    if model_name == "DecisionTree":
        return DecisionTreeClassifier(**params)

    if model_name == "SVM":
        return SVC(**params)

    if model_name == "kNN":
        return KNeighborsClassifier(**params)

    if model_name == "GBDT":
        return GradientBoostingClassifier(**params)

    if model_name == "RandomForest":
        return RandomForestClassifier(**params)

    if model_name == "XGBoost":
        return XGBClassifier(**params, eval_metric="logloss", verbosity=0)

    if model_name == "AdaBoost":
        return AdaBoostClassifier(**params)

    if model_name == "CatBoost":
        return CatBoostClassifier(**params)

    raise ValueError(model_name)


def get_search_space(trial, model_name):
    if model_name == "LogisticRegression":
        penalty = trial.suggest_categorical("penalty", ["l2"])
        C = trial.suggest_categorical("C", [0.001, 0.01, 0.1, 1, 10, 100])
        return {"penalty": penalty, "C": C, "solver": "liblinear", "max_iter": 2000}

    if model_name == "DecisionTree":
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "max_depth": trial.suggest_categorical("max_depth", [3, 5, 10, 20, None]),
            "min_samples_split": trial.suggest_categorical(
                "min_samples_split", [2, 5, 10]
            ),
            "min_samples_leaf": trial.suggest_categorical(
                "min_samples_leaf", [1, 2, 4]
            ),
        }

    if model_name == "SVM":
        C = trial.suggest_float("C", 1e-3, 100.0, log=True)
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear", "poly"])
        # Conditional gamma search
        if kernel in ["rbf", "poly"]:
            gamma = trial.suggest_float("gamma", 1e-4, 10.0, log=True)
        else:
            gamma = "scale"

        return {"C": C, "kernel": kernel, "gamma": gamma}

    if model_name == "kNN":
        return {
            "n_neighbors": trial.suggest_categorical("n_neighbors", [3, 5, 7]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }

    if model_name == "GBDT":
        return {
            "n_estimators": trial.suggest_categorical(
                "n_estimators", [20, 50, 150, 100, 200]
            ),
            "learning_rate": trial.suggest_categorical(
                "learning_rate", [0.01, 0.05, 0.1, 0.2]
            ),
            "max_depth": trial.suggest_categorical("max_depth", [3, 5, 7, 10]),
        }

    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 20),
        }

    if model_name == "XGBoost":
        return {
            "learning_rate": trial.suggest_categorical(
                "learning_rate", [0.01, 0.05, 0.1, 0.2]
            ),
            "max_depth": trial.suggest_categorical("max_depth", [3, 5, 7, 10]),
            "subsample": trial.suggest_categorical("subsample", [0.5, 0.7, 1.0]),
            "n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 500]),
        }

    if model_name == "AdaBoost":
        return {
            "n_estimators": trial.suggest_categorical(
                "n_estimators", [50, 100, 200, 300]
            ),
            "learning_rate": trial.suggest_categorical("learning_rate", [0.01, 0.1, 1]),
        }

    if model_name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-4, 10.0, log=True),
            "random_seed": 66,
            "loss_function": "Logloss",
            "eval_metric": "Accuracy",
            "verbose": False,
        }

    raise ValueError(model_name)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return super(NumpyEncoder, self).default(obj)


def evaluate_model_lasso_general(
    model_name, X, y, top_k=None, n_trials=30, outer_splits=5, random_state=241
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
    fold_selected_features = []
    fold_n_selected = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X)):

        print(f"\nOuter fold {fold+1}/{outer_splits}")

        X_train_outer, X_test_outer = X[train_idx], X[test_idx]
        y_train_outer, y_test_outer = y[train_idx], y[test_idx]

        # ==========================================================
        # 1. LASSO FEATURE SELECTION (OUTER TRAIN ONLY)
        # ==========================================================
        lasso = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=1.0,  # can be tuned if desired
                        max_iter=500,
                        random_state=random_state,
                    ),
                ),
            ]
        )

        lasso.fit(X_train_outer, y_train_outer)

        coef = lasso.named_steps["clf"].coef_.ravel()
        abs_coef = np.abs(coef)

        if top_k is None:
            # ---- Pure LASSO (sparsity-driven)
            selected_features = np.where(coef != 0)[0]

            if len(selected_features) == 0:
                selected_features = np.argsort(abs_coef)[-1:]

        else:
            # ---- Top-K LASSO
            k = min(top_k, X.shape[1])
            selected_features = np.argsort(abs_coef)[-k:]

        fold_selected_features.append(selected_features)
        fold_n_selected.append(len(selected_features))

        X_train_sel = X_train_outer[:, selected_features]
        X_test_sel = X_test_outer[:, selected_features]


        # Inner Loop (hyperparameter optimization)
        def objective(trial):
            params = get_search_space(trial, model_name)
            model = build_model(model_name, params)

            score = cross_val_score(
                model, X_train_sel, y_train_outer, cv=3, scoring="accuracy", n_jobs=-1
            ).mean()

            return score

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        fold_best_params.append(best_params)

        # Retrain using optimized hyperparameters
        best_model = build_model(model_name, best_params)
        best_model.fit(X_train_sel, y_train_outer)

        # Model Evaluation
        y_pred = best_model.predict(X_test_sel)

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
        "selected_features": fold_selected_features,
        "n_selected_features": np.array(fold_n_selected),
    }


if __name__ == "__main__":
    # Edit  the dataset here
    DATASET = 'cobre'
    ATLAS = [90, 116]
    METRICS = ["ii"]
    # --> None is defined as the number of features selected by LASSO <--
    LASSO_K_VALUES = [None, 8, 16, 24, 32, 43, 48]
    MODELS = [
        "LogisticRegression",
        "SVM",
        "kNN",
        "GBDT",
        "DecisionTree",
        "CatBoost",
        "XGBoost",
        "AdaBoost",
    ]

    for atlas, k in itertools.product(ATLAS, LASSO_K_VALUES):
        # Load the dataset, the mean tubal scalar profiles (hypergraph features)
        X, y = load_dataset("cobre", atlas)  # Load dataset for the current atlas
        for model_name in MODELS:
            print(
                f"\n Running nested CV for: {model_name} with atlas {atlas}, and k {k}"
            )
            results = evaluate_model_lasso_general(
                model_name, X, y, k, n_trials=30, outer_splits=5, random_state=RANDOM_STATE
            )
            folder_name = f"Results_{DATASET}_AAL{atlas}"
            os.makedirs(folder_name, exist_ok=True)
            with open(
                f"{folder_name}/results_atlas_{atlas}_{model_name}_lasso_k_{k}.json",
                "w",
            ) as f:
                json.dump(results, f, cls=NumpyEncoder, indent=4)
