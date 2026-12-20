import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


# Load feature dataset
df = pd.read_csv(
    "programs/01-retail-sales-intelligence/outputs/sales_forecasting_features_v2.csv"
)

# Define reduced feature set
lag_features = [
    "lag_7",
    "lag_14",
    "lag_30"
]

X = df[lag_features]
y = df["daily_revenue"]

# Configure time series cross-validation
tscv = TimeSeriesSplit(
    n_splits=3,
    test_size=45
)

# Define hyperparameter grid
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [4, 6, 8],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 3]
}

# Initialize Random Forest
rf = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

# Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=tscv,
    n_jobs=-1,
    verbose=1
)

# Run hyperparameter tuning
grid_search.fit(X, y)

# Display results
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation MAE:")
print(-grid_search.best_score_)

print("\nBest Estimator:")
print(grid_search.best_estimator_)

# Analyze cross-validation results
cv_results = pd.DataFrame(grid_search.cv_results_)

best_index = grid_search.best_index_

fold_scores = [
    -cv_results.loc[best_index, f"split{i}_test_score"]
    for i in range(3)
]

print("\nBest Model MAE by Fold:")

for i, score in enumerate(fold_scores, start=1):
    print(f"Fold {i}: {score:,.2f}")

print("\nMean MAE:", f"{sum(fold_scores) / len(fold_scores):,.2f}")

print(
    "Standard Deviation:",
    f"{pd.Series(fold_scores).std():,.2f}"
)