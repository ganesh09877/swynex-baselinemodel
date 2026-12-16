import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

#  LOAD DATASET
df = pd.read_csv("data.csv", encoding="utf-8-sig")

#  CLEAN COLUMN NAMES
df.columns = df.columns.str.strip()

# Remove spaces from text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

#  CONVERT TARGET TO NUMERIC
df["Values"] = pd.to_numeric(df["Values"], errors="coerce")

# Remove missing target values
df = df.dropna(subset=["Values"])

# SELECT FEATURES AND TARGET
X = df.drop(columns=["Values"])
y = df["Values"]

# Identify categorical and numerical features
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

#  PREPROCESSING
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer(transformers=[
    ("cat", categorical_transformer, categorical_features),
    ("num", numerical_transformer, numerical_features)
])

#  SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# DUMMY BASELINE MODEL
dummy_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DummyRegressor(strategy="mean"))
])

dummy_model.fit(X_train, y_train)
dummy_predictions = dummy_model.predict(X_test)

# RANDOM FOREST MODEL
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# 9. EVALUATION FUNCTION
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("-------------------------")
    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

#  DISPLAY RESULTS
evaluate_model(
    "Dummy Baseline Model",
    y_test,
    dummy_predictions
)

evaluate_model(
    "Random Forest Model",
    y_test,
    rf_predictions
)

print("\nModel evaluation completed!")