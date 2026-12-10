# Project CSV Datasets

All sample and operational CSV files are organized in this folder by purpose.

## 1. Vaccine Demand Forecasting & Inventory Simulation CSVs
Upload any of these at `/admin` (`POST /api/admin/upload`) to replace a vaccine series.
Columns: `date, demand, advance_bookings` (`1,461` daily rows, `2022-01-01` to `2025-12-31`).

| File | Vaccine | Rows | Purpose |
| ---- | ------- | ---- | ------- |
| `vaccine_demand_DPT.csv` | DPT (Tdap) | 1,461 | Daily booster & pre-travel demand series |
| `vaccine_demand_FLU.csv` | Influenza | 1,461 | Seasonal winter-peak demand series |
| `vaccine_demand_JEC.csv` | Japanese Encephalitis | 1,461 | Sparse, zero-inflated travel demand series |
| `vaccine_demand_VER.csv` | Rabies (Verorab) | 1,461 | Variable post-exposure prophylaxis demand series |

## 2. Model Workbench (Classification Train & Predict) CSVs
Use these in the Admin Console (`/admin/upload`, `/admin/train`) and Clinician Workspace (`/user/predict`).

| File | Rows | Columns | Purpose |
| ---- | ---- | ------- | ------- |
| `workbench_training_dataset.csv` | 400 | `feature_0..feature_5, target` | Admin dataset upload & model training (3 classes: `0`, `1`, `2`) |
| `workbench_prediction_sample.csv` | 25 | `feature_0..feature_5` | Clinician inference input without target column (`/user/predict`) |
| `workbench_prediction_with_truth.csv` | 25 | `feature_0..feature_5, target` | Inference input including ground-truth labels for accuracy evaluation |
