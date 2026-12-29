# CodeAlpha - Car Price Prediction with Machine Learning (Task 3)

## Project Overview
This project builds an end-to-end regression pipeline to predict used car selling prices from vehicle attributes such as brand, manufacturing year, horsepower, mileage, kilometers driven, fuel type, transmission, and owner history.

## Tech Stack
- **Language:** Python 3.x
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `Pipeline`)
- **Model Persistence:** Joblib
- **Notebook:** Jupyter (`nbformat`)

## Dataset Description
- **File:** `data/car_data.csv` (auto-generated with 600 realistic rows if no existing CSV is present; loader supports flexible target/feature schemas for CodeAlpha's CSV).
- **Shape:** 600 rows × 9 columns (`Brand`, `Year`, `Horsepower`, `Mileage_kmpl`, `Kms_Driven`, `Fuel_Type`, `Transmission`, `Owner_Type`, `Selling_Price`).

## Methodology
1. **Feature Engineering:** Derived `Car_Age` from `Year` (`2025 - Year`) and dropped high-cardinality free-text columns if present.
2. **Preprocessing Pipeline:** Used `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")` for categorical features and `StandardScaler` for linear models.
3. **Model Training & Comparison:** Trained **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** on an 80/20 train-test split (`random_state=42`).
4. **Evaluation & Diagnostics:** Evaluated models using **R² Score**, **MAE**, **MSE**, and **RMSE**, and generated Actual vs. Predicted, Feature Importance, and Residual Distribution plots in `outputs/`.
5. **Model Serialization:** Saved the best-performing pipeline to `models/car_price_model.pkl`.

## Key Results & Metrics

| Model | R² Score | MAE | MSE | RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor (Best)** | **0.9728** | **0.3892** | **0.3582** | **0.5985** |
| Random Forest Regressor | 0.9595 | 0.4245 | 0.5339 | 0.7307 |
| Linear Regression | 0.7701 | 1.1732 | 3.0332 | 1.7416 |

- **Best Performing Model:** Gradient Boosting Regressor, achieving **R² = 0.9728** and **RMSE = 0.5985**.

## How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the training & evaluation script
python car_price_prediction.py
```
You can also open and run `car_price_prediction.ipynb` in JupyterLab or VS Code.

## Folder Structure
```text
CodeAlpha_Car_Price_Prediction/
├── data/
│   └── car_data.csv
├── models/
│   └── car_price_model.pkl
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── residual_distribution.png
├── car_price_prediction.ipynb
├── car_price_prediction.py
├── README.md
└── requirements.txt
```
