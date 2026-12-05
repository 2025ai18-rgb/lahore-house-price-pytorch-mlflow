# Lahore House Price Prediction: PyTorch + Optuna + MLflow (Project 3)

A PyTorch neural network (MLP) that predicts the sale price (PKR) of houses in Lahore.
Hyperparameters are tuned with **Optuna**, and every trial and the final model are tracked
with **MLflow**. The final model is evaluated once on the same held-out test set as
Project 2, so the neural network can be compared fairly with the scikit-learn pipeline.

## Dataset
- Same cleaned data as Project 2: `lahore_data.csv` (20,192 Lahore houses for sale, 146 locations),
  built from the Zameen.com listings dataset on Kaggle
  ([kaggle dataset](https://www.kaggle.com/datasets/howisusmanali/house-price-prediction-zameencom-dataset)).
- **Features:** `area` (sq ft), `bedrooms`, `bathrooms`, `location`, `property_type`. **Target:** `price` (PKR).
- The data is a few years old and about 95% of the listings are houses.

## Method
1. **Split:** 80% train+validation / 20% test (`random_state=42`, identical to Project 2, so the test set is the same).
   15% of the training part is used as a validation set for early stopping and for Optuna.
2. **Preprocessing** (fitted on the training part only): median imputation + `StandardScaler` for numeric
   columns, most-frequent imputation + `OneHotEncoder` for categorical columns.
3. **Target:** `log1p(price)`, then standardised. Predictions are converted back to PKR.
4. **Model:** an MLP built with `torch.nn` (Linear + ReLU + Dropout blocks), trained with Adam and MSE loss,
   using `DataLoader` mini-batches and early stopping (patience 10).
5. **Optuna:** 15 trials (TPE sampler, median pruner) searching
   `n_layers` 1-4, `hidden` {32, 64, 128, 256}, `dropout` 0-0.4, `lr` 1e-4 to 1e-2 (log),
   `weight_decay` 1e-6 to 1e-3 (log), `batch_size` {64, 128, 256}. The objective is the validation loss.
6. **MLflow:** one parent run (`optuna_study`) with one nested run per trial (parameters, per-epoch
   `train_loss` / `val_loss`, validation metrics) and a nested `final_model` run (parameters, test metrics,
   plots, and the logged PyTorch model).
7. **Final model:** retrained with the best parameters and evaluated **once** on the test set.

## Results

**Best hyperparameters (validation loss 0.1081):**
`n_layers=4`, `hidden=256`, `dropout=0.155`, `lr=0.00035`, `weight_decay=0.00031`, `batch_size=256`.

**Test set, same split as Project 2:**

| Model | R² | MAE (PKR) | RMSE (PKR) | MAPE |
|---|---|---|---|---|
| scikit-learn GradientBoosting (Project 2) | 0.812 | 4,410,855 | 9,271,806 | 20.5% |
| **PyTorch MLP (Project 3)** | **0.823** | **4,326,843** | **8,996,903** | **20.4%** |

The neural network is slightly better than the tuned GradientBoosting model, but the difference is small
(one training seed, one split), so the two models should be considered about equally good on this data.
Both are limited by the available features (no exact address, property condition or year built).

## Plots and results
In `project3_outputs/`:
- `loss_curve.png`: training and validation loss of the final model
- `pred_vs_actual.png`: predicted vs actual price on the test set
- `optuna_trials.csv`: every Optuna trial with its parameters and validation loss
- `test_metrics.json`: best parameters and test metrics
- `mlp_state_dict.pt` and `preprocessing.joblib`: the trained network weights and the fitted preprocessing

## Run it
```
py -m pip install -r requirements.txt
py project3_pytorch_mlflow.py --csv lahore_data.csv --trials 15 --epochs 40
py -m mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://localhost:5000
```
Training takes several minutes on a normal laptop CPU. MLflow stores its runs in `mlflow.db` and `mlruns/`.

## Limitations
- Only five features are available, and the data is a few years old.
- Very expensive houses are rare, so they are predicted less accurately.
- Results come from a single data split and a single random seed.
