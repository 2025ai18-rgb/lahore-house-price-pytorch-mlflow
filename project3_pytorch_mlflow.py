"""
Project 3: PyTorch + Optuna + MLflow - Lahore House Price Prediction
--------------------------------------------------------------------
- Trains a PyTorch MLP (neural network) for house price regression.
- Optuna searches hyperparameters (layers, width, dropout, lr, weight decay, batch size).
- MLflow records every trial (params, per-epoch losses, metrics) and the final model.
- The final model is evaluated ONCE on the same held-out test set used in Project 2,
  so the two projects can be compared fairly.

Usage:
    py project3_pytorch_mlflow.py --csv lahore_data.csv --trials 20 --epochs 60
Then view the experiments:
    py -m mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import copy
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("project3_outputs")
OUT.mkdir(exist_ok=True)
DEVICE = torch.device("cpu")


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ DATA
def load_and_split(csv):
    df = pd.read_csv(csv)
    X, y = df.drop(columns=["price"]), df["price"]

    # Same first split as Project 2 (80/20, random_state=42) -> same test set
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    # Validation set (15% of the training part) for early stopping and Optuna
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.15, random_state=SEED)

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])
    # preprocessing is fitted on the training part only (no leakage)
    Xtr = prep.fit_transform(X_train).astype(np.float32)
    Xva = prep.transform(X_val).astype(np.float32)
    Xte = prep.transform(X_test).astype(np.float32)

    # target: log1p then standardise (statistics from the training part only)
    ytr_log = np.log1p(y_train.values)
    t_mean, t_std = float(ytr_log.mean()), float(ytr_log.std())
    scale = lambda v: ((np.log1p(v.values) - t_mean) / t_std).astype(np.float32)

    print(f"Train {Xtr.shape}  Val {Xva.shape}  Test {Xte.shape}  (features after encoding: {Xtr.shape[1]})")
    return {"prep": prep, "Xtr": Xtr, "Xva": Xva, "Xte": Xte,
            "ytr": scale(y_train), "yva": scale(y_val), "y_test_raw": y_test.values,
            "yva_raw": y_val.values, "t_mean": t_mean, "t_std": t_std}


def to_price(pred_scaled, d):
    """Scaled log-price -> PKR."""
    return np.expm1(pred_scaled * d["t_std"] + d["t_mean"])


def regression_metrics(y_true, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
            "mae": float(mean_absolute_error(y_true, pred)),
            "r2": float(r2_score(y_true, pred)),
            "mape_pct": float(np.mean(np.abs((y_true - pred) / y_true)) * 100)}


# ----------------------------------------------------------------- MODEL
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, dropout):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X).to(DEVICE)).cpu().numpy()


def train_model(params, d, max_epochs, on_epoch=None, patience=10):
    """Train one MLP with early stopping. Returns (best_model, history, best_val_loss)."""
    set_seed()
    model = MLP(d["Xtr"].shape[1], params["hidden"], params["n_layers"], params["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(d["Xtr"]), torch.from_numpy(d["ytr"])),
                        batch_size=params["batch_size"], shuffle=True)
    Xva, yva = torch.from_numpy(d["Xva"]), torch.from_numpy(d["yva"])

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        train_loss = total / n
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-5:
            best_val, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if on_epoch is not None and on_epoch(epoch, train_loss, val_loss):
            break  # pruned by Optuna
        if wait >= patience:
            break  # early stopping
    model.load_state_dict(best_state)
    return model, history, best_val


# ---------------------------------------------------------------- OPTUNA
def make_objective(d, max_epochs):
    def objective(trial):
        params = {
            "n_layers": trial.suggest_int("n_layers", 1, 4),
            "hidden": trial.suggest_categorical("hidden", [32, 64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }
        pruned = False
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)

            def on_epoch(epoch, tr, va):
                mlflow.log_metric("train_loss", tr, step=epoch)
                mlflow.log_metric("val_loss", va, step=epoch)
                trial.report(va, epoch)
                return trial.should_prune()

            model, hist, best_val = train_model(params, d, max_epochs, on_epoch)
            if trial.should_prune():
                pruned = True
                mlflow.set_tag("pruned", "true")
            val_pred = to_price(predict(model, d["Xva"]), d)
            m = regression_metrics(d["yva_raw"], val_pred)
            mlflow.log_metric("best_val_loss", best_val)
            mlflow.log_metric("val_rmse_pkr", m["rmse"])
            mlflow.log_metric("val_r2", m["r2"])
            mlflow.log_metric("epochs_run", len(hist["val_loss"]))
        if pruned:
            raise optuna.TrialPruned()
        return best_val
    return objective


def log_model_to_mlflow(model, example):
    """Log the trained PyTorch model to MLflow.
    New MLflow versions need an input_example (the model graph is traced with it)."""
    model.eval()
    attempts = [
        {"name": "model", "input_example": example},                       # MLflow 3.x
        {"artifact_path": "model", "input_example": example},              # MLflow 2.x
        {"name": "model", "input_example": example, "serialization_format": "pickle"},
    ]
    for kwargs in attempts:
        try:
            mlflow.pytorch.log_model(model, **kwargs)
            print("Model logged to MLflow.")
            return
        except Exception as err:  # try the next way of logging
            print(f"log_model attempt failed ({type(err).__name__}): {str(err)[:120]}")
    raise RuntimeError("Could not log the model to MLflow")


# ------------------------------------------------------------------ MAIN
def main(csv, n_trials, max_epochs):
    d = load_and_split(csv)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lahore-house-price-pytorch")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    def progress(study, trial):
        val = f"{trial.value:.4f}" if trial.value is not None else "pruned"
        print(f"Trial {trial.number + 1}/{n_trials}: val loss = {val}  | best so far = {study.best_value:.4f}")

    with mlflow.start_run(run_name="optuna_study"):
        study.optimize(make_objective(d, max_epochs), n_trials=n_trials, callbacks=[progress])
        best = study.best_params
        print("\nBest hyperparameters:", best)
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_val_loss", study.best_value)
        study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)
        mlflow.log_artifact(str(OUT / "optuna_trials.csv"))

        # ---- final model: best params, evaluated ONCE on the held-out test set
        with mlflow.start_run(run_name="final_model", nested=True):
            mlflow.log_params(best)
            model, hist, best_val = train_model(best, d, max_epochs=max_epochs * 2)
            for i, (tr, va) in enumerate(zip(hist["train_loss"], hist["val_loss"])):
                mlflow.log_metric("train_loss", tr, step=i)
                mlflow.log_metric("val_loss", va, step=i)

            test_pred = to_price(predict(model, d["Xte"]), d)
            m = regression_metrics(d["y_test_raw"], test_pred)
            for k, v in m.items():
                mlflow.log_metric(f"test_{k}", v)
            print("\n=== FINAL TEST SET RESULTS (PyTorch MLP) ===")
            print(json.dumps(m, indent=2))

            # plots
            plt.figure(figsize=(6, 4))
            plt.plot(hist["train_loss"], label="train")
            plt.plot(hist["val_loss"], label="validation")
            plt.xlabel("epoch"); plt.ylabel("MSE (scaled log price)"); plt.legend()
            plt.title("Training curves"); plt.tight_layout()
            plt.savefig(OUT / "loss_curve.png", dpi=150); plt.close()

            plt.figure(figsize=(5, 5))
            plt.scatter(d["y_test_raw"], test_pred, alpha=0.4)
            lim = [0, max(d["y_test_raw"].max(), test_pred.max())]
            plt.plot(lim, lim, "r--"); plt.xlabel("Actual price"); plt.ylabel("Predicted price")
            plt.title("PyTorch MLP: Predicted vs Actual"); plt.tight_layout()
            plt.savefig(OUT / "pred_vs_actual.png", dpi=150); plt.close()

            # save model + preprocessing, and log them to MLflow
            torch.save(model.state_dict(), OUT / "mlp_state_dict.pt")
            joblib.dump({"prep": d["prep"], "t_mean": d["t_mean"], "t_std": d["t_std"], "params": best},
                        OUT / "preprocessing.joblib")
            json.dump({"best_params": best, **{f"test_{k}": v for k, v in m.items()}},
                      open(OUT / "test_metrics.json", "w"), indent=2)
            for f in ["loss_curve.png", "pred_vs_actual.png", "test_metrics.json", "preprocessing.joblib"]:
                mlflow.log_artifact(str(OUT / f))
            log_model_to_mlflow(model, d["Xte"][:5])

    # comparison with Project 2 (if its metrics file is next to this script)
    for p in [Path("project2_outputs/test_metrics.json"), Path("test_metrics.json")]:
        if p.exists() and p != OUT / "test_metrics.json":
            p2 = json.loads(p.read_text())
            if "test_r2" in p2 and "winner" in p2:
                print("\n=== Project 2 (scikit-learn) vs Project 3 (PyTorch) on the same test set ===")
                print(f"{'':22}{'R2':>8}{'MAE (PKR)':>16}{'RMSE (PKR)':>16}{'MAPE %':>9}")
                print(f"{'sklearn ' + p2['winner']:22}{p2['test_r2']:8.3f}{p2['test_mae']:16,.0f}"
                      f"{p2['test_rmse']:16,.0f}{p2['test_mape_pct']:9.1f}")
                print(f"{'PyTorch MLP':22}{m['r2']:8.3f}{m['mae']:16,.0f}{m['rmse']:16,.0f}{m['mape_pct']:9.1f}")
                break
    print(f"\nSaved results in ./{OUT}/ . To open MLflow: py -m mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="lahore_data.csv")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    main(a.csv, a.trials, a.epochs)
