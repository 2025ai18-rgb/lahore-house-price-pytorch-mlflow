""" Helper functions for the web app: load the trained PyTorch MLP + preprocessing and predict prices."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = Path(__file__).parent
# model files live in project3_outputs/ if that folder exists, otherwise next to this file
OUT_DIR = BASE / "project3_outputs" if (BASE / "project3_outputs").exists() else BASE
SQFT_PER_MARLA = 272.25
SQFT_PER_KANAL = 5445.0   # 20 marla


class MLP(nn.Module):
    """Same network as in project3_pytorch_mlflow.py (needed to load the saved weights)."""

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


def load_model(out_dir=OUT_DIR):
    """Load the fitted preprocessing, the target scaling values and the trained network."""
    out_dir = Path(out_dir)
    bundle = joblib.load(out_dir / "preprocessing.joblib")   # prep, t_mean, t_std, params
    params = bundle["params"]
    state = torch.load(out_dir / "mlp_state_dict.pt", map_location="cpu", weights_only=True)
    in_dim = state["net.0.weight"].shape[1]                  # number of encoded input features
    net = MLP(in_dim, params["hidden"], params["n_layers"], params["dropout"])
    net.load_state_dict(state)
    net.eval()
    return {"net": net, "prep": bundle["prep"],
            "t_mean": bundle["t_mean"], "t_std": bundle["t_std"]}


def get_options(model):
    """Read the allowed locations and property types from the fitted OneHotEncoder."""
    prep = model["prep"]
    enc = prep.named_transformers_["cat"].named_steps["oh"]
    cat_cols = prep.transformers_[1][2]
    options = dict(zip(cat_cols, enc.categories_))
    return sorted(options["location"]), sorted(options["property_type"])


def to_sqft(value, unit):
    # Convert the given area into square feet
    return value * {"Marla": SQFT_PER_MARLA, "Kanal": SQFT_PER_KANAL, "Square feet": 1.0}[unit]


def predict_price(model, area_sqft, bedrooms, bathrooms, location, property_type):
    row = pd.DataFrame([{
        "area": float(area_sqft), "bedrooms": int(bedrooms), "bathrooms": int(bathrooms),
        "location": location, "property_type": property_type,
    }])
    # Apply preprocessing before price prediction
    x = model["prep"].transform(row).astype(np.float32)
    with torch.no_grad():
        pred_scaled = model["net"](torch.from_numpy(x)).item()
    # scaled log-price -> PKR (same inverse as in the training script)
    return float(np.expm1(pred_scaled * model["t_std"] + model["t_mean"]))


def format_pkr(price):
    """Format a price the way it is quoted in Pakistan (Crore / Lakh)."""
    if price >= 1e7:
        return f"{price / 1e7:.2f} Crore"
    return f"{price / 1e5:.1f} Lakh"
