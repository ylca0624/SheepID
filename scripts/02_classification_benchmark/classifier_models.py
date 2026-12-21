from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from genotype_io import impute_train_mean, standardize_train

LINEAR_MODELS = {"Logistic_L2", "MLP_Shallow"}
CLASS_WEIGHT_MODELS = {"Logistic_L2", "ExtraTrees"}
SAMPLE_WEIGHT_MODELS = {"LightGBM", "XGBoost"}
LOSS_WEIGHT_MODELS = {"MLP_Shallow"}


def assert_no_double_weighting(class_weight, sample_weight) -> None:
    if class_weight is not None and sample_weight is not None:
        raise RuntimeError(
            "DOUBLE WEIGHTING DETECTED: class_weight and sample_weight are mutually exclusive."
        )


def _fixed_weight_mode(cfg: dict, model_name: str) -> str:
    mode = str(cfg["compact_tuning"]["grids"][model_name]["weight_mode"])
    allowed = {
        "Logistic_L2": {"class_weight"},
        "ExtraTrees": {"class_weight"},
        "LightGBM": {"sample_weight"},
        "XGBoost": {"sample_weight"},
        "MLP_Shallow": {"loss_weight"},
    }
    if mode not in allowed[model_name]:
        raise RuntimeError(f"Invalid fixed weight mode for {model_name}: {mode}")
    return mode


def compact_grid(cfg: dict, model_name: str) -> list[dict]:
    candidates = cfg["compact_tuning"]["grids"][model_name]["candidates"]
    if not candidates:
        raise RuntimeError(f"Empty compact tuning grid for {model_name}")
    return [copy.deepcopy(x) for x in candidates]


def expected_fit_count(cfg: dict, model_name: str) -> int:
    return len(compact_grid(cfg, model_name)) * int(cfg["compact_tuning"]["inner_folds"]) + 1


@dataclass
class FittedPipeline:
    model_name: str
    weight_mode: str
    selected_params: dict
    model: object
    impute_mean: np.ndarray
    scale_mean: np.ndarray | None
    scale_std: np.ndarray | None
    classes: np.ndarray
    effective_iterations: int | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isnan(X), self.impute_mean, X).astype(np.float32)
        if self.scale_mean is not None:
            X = ((X - self.scale_mean) / self.scale_std).astype(np.float32)
        return X

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.transform(X))


class TorchMLP:
    def __init__(self, input_dim: int, n_classes: int, params: dict, threads: int, seed: int):
        import torch

        self.torch = torch
        self.params = copy.deepcopy(params)
        self.seed = int(seed)
        self.classes_ = np.arange(n_classes, dtype=np.int64)
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(threads))

        layers: list[object] = []
        previous = int(input_dim)
        for hidden in params["hidden"]:
            layers.extend(
                [
                    torch.nn.Linear(previous, int(hidden)),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(float(params["dropout"])),
                ]
            )
            previous = int(hidden)
        layers.append(torch.nn.Linear(previous, int(n_classes)))
        self.net = torch.nn.Sequential(*layers)

    def _loss(self, y: np.ndarray):
        torch = self.torch
        counts = np.bincount(y.astype(np.int64), minlength=len(self.classes_))
        weights = len(y) / (len(self.classes_) * np.maximum(counts, 1))
        return torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    def fit_with_validation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> int:
        """Train with explicit inner-validation data and return the selected epoch count."""
        torch = self.torch
        loss_fn = self._loss(y)
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        tx = torch.tensor(X, dtype=torch.float32)
        ty = torch.tensor(y.astype(np.int64), dtype=torch.long)
        vx = torch.tensor(X_val, dtype=torch.float32)
        vy = torch.tensor(y_val.astype(np.int64), dtype=torch.long)
        batch = min(128, len(X))
        rng = np.random.default_rng(self.seed)
        best_state = None
        best_loss = np.inf
        best_epoch = 1
        bad = 0

        for epoch in range(1, int(self.params["epochs"]) + 1):
            self.net.train()
            permutation = rng.permutation(len(X))
            for idx in np.array_split(permutation, max(1, math.ceil(len(X) / batch))):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.net(tx[idx]), ty[idx])
                loss.backward()
                optimizer.step()

            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(vx), vy).item()
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_epoch = epoch
                bad = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.net.state_dict().items()
                }
            else:
                bad += 1
                if bad >= int(self.params["patience"]):
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return int(best_epoch)

    def fit_fixed_epochs(self, X: np.ndarray, y: np.ndarray, epochs: int) -> "TorchMLP":
        """Retrain on all available outer-training data using the inner-selected epoch count."""
        torch = self.torch
        loss_fn = self._loss(y)
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        tx = torch.tensor(X, dtype=torch.float32)
        ty = torch.tensor(y.astype(np.int64), dtype=torch.long)
        batch = min(128, len(X))
        rng = np.random.default_rng(self.seed)
        for _ in range(max(1, int(epochs))):
            self.net.train()
            permutation = rng.permutation(len(X))
            for idx in np.array_split(permutation, max(1, math.ceil(len(X) / batch))):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.net(tx[idx]), ty[idx])
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            probabilities = torch.softmax(
                self.net(torch.tensor(X, dtype=torch.float32)), dim=1
            )
        return probabilities.cpu().numpy()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("torch", None)
        return state

    def __setstate__(self, state):
        import torch

        self.__dict__.update(state)
        self.torch = torch


def _preprocess_train_validation(
    X_train: np.ndarray,
    X_validation: np.ndarray,
    scale: bool,
):
    train, validation, impute_mean = impute_train_mean(X_train, X_validation)
    if scale:
        train, validation, scale_mean, scale_std = standardize_train(train, validation)
    else:
        scale_mean = scale_std = None
    return train, validation, impute_mean, scale_mean, scale_std


def _preprocess_all(X: np.ndarray, scale: bool):
    transformed, impute_mean = impute_train_mean(X)
    if scale:
        transformed, scale_mean, scale_std = standardize_train(transformed)
    else:
        scale_mean = scale_std = None
    return transformed, impute_mean, scale_mean, scale_std


def _construct_sklearn_model(
    model_name: str,
    params: dict,
    weight_mode: str,
    threads: int,
    seed: int,
    *,
    inner_fit: bool,
    cfg: dict,
    effective_iterations: int | None = None,
):
    class_weight = "balanced" if weight_mode == "class_weight" else None

    if model_name == "Logistic_L2":
        return LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            C=float(params["C"]),
            max_iter=int(params["max_iter"]),
            class_weight=class_weight,
            n_jobs=int(threads),
            random_state=int(seed),
        )
    if model_name == "ElasticNet":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=float(params["C"]),
            l1_ratio=float(params["l1_ratio"]),
            max_iter=int(params["max_iter"]),
            class_weight=class_weight,
            n_jobs=int(threads),
            random_state=int(seed),
        )
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=int(params["n_estimators"]),
            max_features=params["max_features"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight=class_weight,
            n_jobs=int(threads),
            random_state=int(seed),
        )
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        maximum = int(cfg["compact_tuning"]["grids"][model_name]["max_n_estimators"])
        n_estimators = maximum if inner_fit else int(effective_iterations or maximum)
        return LGBMClassifier(
            objective="multiclass",
            n_estimators=n_estimators,
            verbosity=-1,
            n_jobs=int(threads),
            random_state=int(seed),
            **params,
        )
    if model_name == "XGBoost":
        from xgboost import XGBClassifier

        maximum = int(cfg["compact_tuning"]["grids"][model_name]["max_n_estimators"])
        n_estimators = maximum if inner_fit else int(effective_iterations or maximum)
        kwargs = dict(
            objective="multi:softprob",
            tree_method="hist",
            eval_metric="mlogloss",
            n_estimators=n_estimators,
            n_jobs=int(threads),
            random_state=int(seed),
            **params,
        )
        if inner_fit:
            kwargs["early_stopping_rounds"] = int(
                cfg["compact_tuning"]["grids"][model_name]["early_stopping_rounds"]
            )
        return XGBClassifier(**kwargs)
    raise ValueError(model_name)


def _fit_candidate_on_inner_split(
    model_name: str,
    params: dict,
    weight_mode: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    cfg: dict,
    threads: int,
    seed: int,
) -> tuple[float, int | None]:
    if len(np.unique(y_train)) != len(np.unique(np.concatenate([y_train, y_validation]))):
        raise RuntimeError("An inner-training split is missing one or more breeds")

    scale = model_name in LINEAR_MODELS
    train, validation, _, _, _ = _preprocess_train_validation(
        X_train, X_validation, scale
    )

    if model_name == "MLP_Shallow":
        model = TorchMLP(
            train.shape[1], len(np.unique(y_train)), params, threads, seed
        )
        best_epoch = model.fit_with_validation(train, y_train, validation, y_validation)
        probability = model.predict_proba(validation)
        prediction = model.classes_[np.argmax(probability, axis=1)]
        return (
            float(f1_score(y_validation, prediction, average="macro", zero_division=0)),
            int(best_epoch),
        )

    model = _construct_sklearn_model(
        model_name,
        params,
        weight_mode,
        threads,
        seed,
        inner_fit=True,
        cfg=cfg,
    )
    sample_weight = (
        compute_sample_weight("balanced", y_train)
        if weight_mode == "sample_weight"
        else None
    )
    validation_weight = (
        compute_sample_weight("balanced", y_validation)
        if weight_mode == "sample_weight"
        else None
    )
    assert_no_double_weighting(getattr(model, "class_weight", None), sample_weight)

    if model_name == "LightGBM":
        import lightgbm as lgb

        callbacks = [
            lgb.early_stopping(
                stopping_rounds=int(
                    cfg["compact_tuning"]["grids"][model_name][
                        "early_stopping_rounds"
                    ]
                ),
                first_metric_only=True,
                verbose=False,
            )
        ]
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(validation, y_validation)],
            "callbacks": callbacks,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
            fit_kwargs["eval_sample_weight"] = [validation_weight]
        model.fit(train, y_train, **fit_kwargs)
        best_iteration = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
    elif model_name == "XGBoost":
        fit_kwargs = {
            "eval_set": [(validation, y_validation)],
            "verbose": False,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
            fit_kwargs["sample_weight_eval_set"] = [validation_weight]
        model.fit(train, y_train, **fit_kwargs)
        best_iteration = int(getattr(model, "best_iteration", model.n_estimators - 1)) + 1
    else:
        if sample_weight is None:
            model.fit(train, y_train)
        else:
            model.fit(train, y_train, sample_weight=sample_weight)
        best_iteration = None

    probability = model.predict_proba(validation)
    prediction = np.asarray(model.classes_)[np.argmax(probability, axis=1)]
    score = float(
        f1_score(y_validation, prediction, average="macro", zero_division=0)
    )
    return score, best_iteration


def _fit_selected_on_all_outer_training(
    model_name: str,
    params: dict,
    weight_mode: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    threads: int,
    seed: int,
    effective_iterations: int | None,
) -> FittedPipeline:
    scale = model_name in LINEAR_MODELS
    transformed, impute_mean, scale_mean, scale_std = _preprocess_all(X, scale)

    if model_name == "MLP_Shallow":
        epochs = int(effective_iterations or params["epochs"])
        model = TorchMLP(
            transformed.shape[1], len(np.unique(y)), params, threads, seed
        )
        model.fit_fixed_epochs(transformed, y, epochs)
    else:
        model = _construct_sklearn_model(
            model_name,
            params,
            weight_mode,
            threads,
            seed,
            inner_fit=False,
            cfg=cfg,
            effective_iterations=effective_iterations,
        )
        sample_weight = (
            compute_sample_weight("balanced", y)
            if weight_mode == "sample_weight"
            else None
        )
        assert_no_double_weighting(getattr(model, "class_weight", None), sample_weight)
        if sample_weight is None:
            model.fit(transformed, y)
        else:
            model.fit(transformed, y, sample_weight=sample_weight)

    return FittedPipeline(
        model_name=model_name,
        weight_mode=weight_mode,
        selected_params=copy.deepcopy(params),
        model=model,
        impute_mean=impute_mean,
        scale_mean=scale_mean,
        scale_std=scale_std,
        classes=np.asarray(model.classes_),
        effective_iterations=effective_iterations,
    )


def tune_compact_and_fit(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    threads: int,
    seed: int,
) -> tuple[FittedPipeline, list[dict], dict]:
    """Panel-specific compact inner tuning followed by one outer-training refit.

    Feature method, panel size, and model are fixed by the benchmark task. Only
    the compact hyperparameter grid for that fixed model is tuned. Weighting is
    preregistered and is not searched.
    """
    grid = compact_grid(cfg, model_name)
    weight_mode = _fixed_weight_mode(cfg, model_name)
    n_inner = int(cfg["compact_tuning"]["inner_folds"])
    splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=int(seed))
    splits = list(splitter.split(X, y))
    n_classes = len(np.unique(y))
    for inner_train, inner_validation in splits:
        if len(np.unique(y[inner_train])) != n_classes:
            raise RuntimeError("Inner-training fold lacks one or more breeds")
        if len(np.unique(y[inner_validation])) != n_classes:
            raise RuntimeError("Inner-validation fold lacks one or more breeds")

    results: list[dict] = []
    for candidate_index, params in enumerate(grid):
        scores: list[float] = []
        iterations: list[int] = []
        for inner_fold, (inner_train, inner_validation) in enumerate(splits, start=1):
            score, effective = _fit_candidate_on_inner_split(
                model_name=model_name,
                params=params,
                weight_mode=weight_mode,
                X_train=X[inner_train],
                y_train=y[inner_train],
                X_validation=X[inner_validation],
                y_validation=y[inner_validation],
                cfg=cfg,
                threads=threads,
                seed=int(seed + candidate_index * 100 + inner_fold),
            )
            scores.append(score)
            if effective is not None:
                iterations.append(int(effective))

        results.append(
            {
                "candidate_index": candidate_index,
                "params": copy.deepcopy(params),
                "weight_mode": weight_mode,
                "inner_macro_f1_mean": float(np.mean(scores)),
                "inner_macro_f1_sd": float(np.std(scores, ddof=0)),
                "inner_fold_scores": [float(x) for x in scores],
                "inner_effective_iterations": iterations,
                "median_effective_iterations": (
                    int(np.median(iterations)) if iterations else None
                ),
            }
        )

    results.sort(
        key=lambda row: (
            -row["inner_macro_f1_mean"],
            row["inner_macro_f1_sd"],
            row["candidate_index"],
        )
    )
    selected = copy.deepcopy(results[0])
    effective_iterations = selected["median_effective_iterations"]
    if model_name in {"LightGBM", "XGBoost"} and effective_iterations is not None:
        effective_iterations = max(10, int(effective_iterations))
    if model_name == "MLP_Shallow" and effective_iterations is not None:
        effective_iterations = max(1, int(effective_iterations))

    fitted = _fit_selected_on_all_outer_training(
        model_name=model_name,
        params=selected["params"],
        weight_mode=weight_mode,
        X=X,
        y=y,
        cfg=cfg,
        threads=threads,
        seed=int(seed + 999_999),
        effective_iterations=effective_iterations,
    )
    selected_summary = {
        "model": model_name,
        "weight_mode": weight_mode,
        "selected_params": selected["params"],
        "inner_macro_f1_mean": selected["inner_macro_f1_mean"],
        "inner_macro_f1_sd": selected["inner_macro_f1_sd"],
        "effective_iterations": effective_iterations,
        "n_candidates": len(grid),
        "inner_folds": n_inner,
        "expected_fits_for_task": len(grid) * n_inner + 1,
    }
    return fitted, results, selected_summary


def fit_selected_params(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    threads: int,
    seed: int,
    selected_params: dict,
    weight_mode: str,
    effective_iterations: int | None = None,
) -> FittedPipeline:
    """Fit an already inner-selected configuration on all supplied training data."""
    expected_mode = _fixed_weight_mode(cfg, model_name)
    if str(weight_mode) != expected_mode:
        raise RuntimeError(
            f"Weight mode mismatch for {model_name}: selected={weight_mode}, expected={expected_mode}"
        )
    return _fit_selected_on_all_outer_training(
        model_name=model_name,
        params=copy.deepcopy(selected_params),
        weight_mode=expected_mode,
        X=X,
        y=y,
        cfg=cfg,
        threads=threads,
        seed=seed,
        effective_iterations=effective_iterations,
    )
