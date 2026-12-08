import numpy as np
import pandas as pd
import joblib
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def make_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    surface = rng.integers(40, 250, n)
    bedrooms = rng.integers(1, 6, n)
    location_score = rng.integers(1, 11, n)
    price = (
        surface * 8000
        + bedrooms * 50000
        + location_score * 30000
        + rng.normal(0, 50000, n)
    )
    return pd.DataFrame({
        "surface": surface,
        "bedrooms": bedrooms,
        "location_score": location_score,
        "price": price,
    })


def main():
    df = make_data()
    X = df[["surface", "bedrooms", "location_score"]]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment("house-price-prediction")

    best_rmse = float("inf")
    best_model = None

    # Try a few settings; each one becomes a tracked "run"
    for n_estimators in [50, 100, 200]:
        for max_depth in [5, 10, None]:
            with mlflow.start_run():
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=42,
                )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)

                mae = mean_absolute_error(y_test, pred)
                rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
                r2 = r2_score(y_test, pred)

                # Log what you tried and how it did
                mlflow.log_param("n_estimators", n_estimators)
                mlflow.log_param("max_depth", max_depth)
                mlflow.log_metric("mae", mae)
                mlflow.log_metric("rmse", rmse)
                mlflow.log_metric("r2", r2)

                print(f"n={n_estimators:<4} depth={str(max_depth):<5} "
                      f"MAE={mae:,.0f}  RMSE={rmse:,.0f}  R2={r2:.4f}")

                if rmse < best_rmse:
                    best_rmse, best_model = rmse, model

    # Save the best model
    joblib.dump(best_model, "house_price_model.pkl")
    print(f"\nBest RMSE: {best_rmse:,.0f} MAD -> saved house_price_model.pkl")


if __name__ == "__main__":
    main()