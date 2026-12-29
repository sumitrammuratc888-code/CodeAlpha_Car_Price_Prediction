"""
CodeAlpha Data Science Internship - Task 3: Car Price Prediction
Predicts used car selling prices using Linear Regression, Random Forest,
and Gradient Boosting Regressors with feature engineering and evaluation.
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
CURRENT_YEAR = 2025


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (DATA_DIR, OUTPUT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def generate_realistic_car_dataset(csv_path: Path, n_rows: int = 600) -> pd.DataFrame:
    """
    Generate a realistic used car dataset with 600 rows and domain-aligned
    relationships between brand, year, horsepower, mileage, fuel type,
    transmission, owner type, and selling price (in Lakhs INR / $k-equivalent).
    """
    rng = np.random.default_rng(42)

    brands = {
        "Maruti": 5.5,
        "Hyundai": 6.8,
        "Tata": 6.5,
        "Honda": 8.2,
        "Toyota": 11.5,
        "Mahindra": 9.8,
        "Volkswagen": 9.2,
        "BMW": 28.0,
        "Audi": 30.5,
    }
    fuel_types = ["Petrol", "Diesel", "CNG", "Hybrid"]
    transmissions = ["Manual", "Automatic"]
    owner_types = ["First", "Second", "Third"]

    brand_names = list(brands.keys())
    brand_probs = [0.22, 0.18, 0.14, 0.12, 0.10, 0.10, 0.06, 0.04, 0.04]

    rows = []
    for _ in range(n_rows):
        brand = rng.choice(brand_names, p=brand_probs)
        year = int(rng.integers(2008, 2025))
        age = CURRENT_YEAR - year

        is_luxury = brand in ("BMW", "Audi")
        horsepower = int(
            np.clip(
                (rng.normal(185, 30) if is_luxury else rng.normal(98, 24)),
                55,
                280,
            )
        )
        fuel = rng.choice(fuel_types, p=[0.48, 0.36, 0.10, 0.06])
        transmission = rng.choice(
            transmissions,
            p=[0.15, 0.85] if is_luxury else [0.72, 0.28],
        )
        owner = rng.choice(owner_types, p=[0.65, 0.27, 0.08])
        kms_driven = int(np.clip(age * rng.normal(10500, 2800) + rng.normal(5000, 2500), 3000, 220000))
        mileage_kmpl = round(
            float(
                np.clip(
                    (23.5 if fuel == "CNG" else 20.5 if fuel == "Diesel" else 22.0 if fuel == "Hybrid" else 17.5)
                    - 0.03 * (horsepower - 80)
                    + rng.normal(0, 1.4),
                    9.0,
                    30.0,
                )
            ),
            2,
        )

        # Realistic price formula (in Lakhs)
        base = brands[brand]
        hp_premium = 0.065 * (horsepower - 75)
        fuel_adj = {"Petrol": 0.0, "Diesel": 1.1, "CNG": -0.4, "Hybrid": 1.8}[fuel]
        trans_adj = 1.45 if transmission == "Automatic" else 0.0
        owner_mult = {"First": 1.0, "Second": 0.86, "Third": 0.72}[owner]

        depreciation = np.exp(-0.095 * age)
        km_penalty = -0.018 * (kms_driven / 1000.0)

        price = (base + hp_premium + fuel_adj + trans_adj) * depreciation * owner_mult + km_penalty
        price = max(1.1, price + rng.normal(0, 0.45))

        rows.append({
            "Brand": brand,
            "Year": year,
            "Horsepower": horsepower,
            "Mileage_kmpl": mileage_kmpl,
            "Kms_Driven": kms_driven,
            "Fuel_Type": fuel,
            "Transmission": transmission,
            "Owner_Type": owner,
            "Selling_Price": round(float(price), 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Generated realistic dataset at {csv_path.relative_to(BASE_DIR)} | Shape: {df.shape}")
    return df


def load_dataset() -> pd.DataFrame:
    """Load car price CSV if present; otherwise generate synthetic dataset."""
    candidate_paths = [
        DATA_DIR / "car_data.csv",
        DATA_DIR / "car data.csv",
        BASE_DIR / "car_data.csv",
    ]
    existing_path = next((p for p in candidate_paths if p.exists()), None)

    if existing_path is not None:
        df = pd.read_csv(existing_path)
        print(f"Loaded existing dataset from {existing_path.relative_to(BASE_DIR)} | Shape: {df.shape}")
    else:
        df = generate_realistic_car_dataset(DATA_DIR / "car_data.csv", n_rows=600)

    df.columns = [col.strip() for col in df.columns]
    df = df.dropna().copy()
    return df


def preprocess_and_engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """
    Create Car_Age feature, identify target column flexibly, and separate
    numerical and categorical features for preprocessing.
    """
    data = df.copy()
    if "Year" in data.columns and "Car_Age" not in data.columns:
        data["Car_Age"] = CURRENT_YEAR - data["Year"]
        data = data.drop(columns=["Year"])

    target_candidates = ["Selling_Price", "selling_price", "Price", "price"]
    target_col = next((c for c in target_candidates if c in data.columns), data.columns[-1])

    # Drop high-cardinality free-text name column if present (e.g., Car_Name)
    for drop_col in ["Car_Name", "name"]:
        if drop_col in data.columns:
            data = data.drop(columns=[drop_col])

    X = data.drop(columns=[target_col])
    y = data[target_col]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return X, y, numeric_features, categorical_features


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, dict[str, dict], pd.Series]:
    """Train Linear Regression, Random Forest, and Gradient Boosting Regressors."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor_scaled = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    preprocessor_tree = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    models = {
        "Linear Regression": Pipeline([
            ("prep", preprocessor_scaled),
            ("reg", LinearRegression()),
        ]),
        "Random Forest Regressor": Pipeline([
            ("prep", preprocessor_tree),
            ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]),
        "Gradient Boosting Regressor": Pipeline([
            ("prep", preprocessor_tree),
            ("reg", GradientBoostingRegressor(n_estimators=200, learning_rate=0.08, random_state=42)),
        ]),
    }

    records = []
    details = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)

        records.append({
            "Model": name,
            "R2_Score": r2,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
        })
        details[name] = {
            "pipeline": pipeline,
            "y_pred": y_pred,
            "r2": r2,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
        }

        print(f"\n=== {name} ===")
        print(f"R2 Score: {r2:.4f} | MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}")

    results_df = pd.DataFrame(records).sort_values(by="R2_Score", ascending=False)
    return results_df, details, y_test


def plot_results(
    results_df: pd.DataFrame, details: dict[str, dict], y_test: pd.Series
) -> None:
    """Save model comparison, Actual vs Predicted, Feature Importance, and Residuals plots."""
    sns.set_theme(style="whitegrid")

    best_name = results_df.iloc[0]["Model"]
    best_info = details[best_name]
    best_pipeline = best_info["pipeline"]
    y_pred = best_info["y_pred"]

    # 1. Model Comparison (R2 Score)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=results_df, x="Model", y="R2_Score", hue="Model", palette="viridis", legend=False, ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Regression Model Comparison (R2 Score)", fontsize=13, fontweight="bold")
    ax.set_ylabel("R2 Score")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted Scatter Plot
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.75, color="#1f77b4", ax=ax)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit")
    ax.set_title(f"Actual vs Predicted Car Price ({best_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Selling Price (Lakhs)")
    ax.set_ylabel("Predicted Selling Price (Lakhs)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Feature Importance Chart (from best tree-based model or fallback to Random Forest)
    tree_name = best_name if hasattr(best_pipeline.named_steps["reg"], "feature_importances_") else "Random Forest Regressor"
    tree_pipeline = details[tree_name]["pipeline"]
    feature_names = tree_pipeline.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    importances = tree_pipeline.named_steps["reg"].feature_importances_
    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(12)
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", palette="magma", legend=False, ax=ax)
    ax.set_title(f"Top Feature Importances ({tree_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 4. Residual Distribution Plot
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(residuals, kde=True, bins=25, color="#2ca02c", ax=ax)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_title(f"Residual Distribution ({best_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "residual_distribution.png", dpi=150)
    plt.close(fig)


def save_best_model(results_df: pd.DataFrame, details: dict[str, dict]) -> None:
    """Save the best regression pipeline to models/car_price_model.pkl."""
    best_name = results_df.iloc[0]["Model"]
    best_pipeline = details[best_name]["pipeline"]
    model_path = MODEL_DIR / "car_price_model.pkl"
    joblib.dump(best_pipeline, model_path)
    print(f"\nBest Model: {best_name} (R2: {details[best_name]['r2']:.4f}, RMSE: {details[best_name]['rmse']:.4f})")
    print(f"Saved best model to {model_path.relative_to(BASE_DIR)}")


def main() -> None:
    ensure_directories()
    df = load_dataset()
    X, y, num_cols, cat_cols = preprocess_and_engineer(df)
    results_df, details, y_test = train_and_evaluate(X, y, num_cols, cat_cols)
    print("\n--- Regression Model Comparison ---")
    print(results_df.to_string(index=False))
    plot_results(results_df, details, y_test)
    save_best_model(results_df, details)
    print("\nAll Car Price Prediction outputs generated successfully.")


if __name__ == "__main__":
    main()
