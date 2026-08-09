import pandas as pd
from sklearn.dummy import DummyRegressor

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import joblib

DATA_PATH = "data/raw/train.csv"
MODEL_PATH = "models/retail_model.joblib"

print("Cargando datos...")

df = pd.read_csv(DATA_PATH)

# Convertir fecha
df["date"] = pd.to_datetime(df["date"])

# Feature Engineering
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek

# Para entrenar rápido usamos una muestra
df = df.sample(n=100_000, random_state=42)

# Variables que usará el modelo
features = [
    "store_nbr",
    "family",
    "onpromotion",
    "year",
    "month",
    "day",
    "day_of_week",
]

target = "sales"

# Ordenar cronológicamente
df = df.sort_values("date")

# División temporal: 80% entrenamiento / 20% prueba
split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print(f"Datos de entrenamiento: {len(X_train)}")
print(f"Datos de prueba: {len(X_test)}")

# Columnas categóricas y numéricas
categorical_features = ["family"]

numeric_features = [
    "store_nbr",
    "onpromotion",
    "year",
    "month",
    "day",
    "day_of_week",
]

# Preprocesamiento
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        (
            "numeric",
            "passthrough",
            numeric_features,
        ),
    ]
)

# Modelo
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
)

# Pipeline completo
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

# Modelo baseline
baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = root_mean_squared_error(y_test, baseline_predictions)

print("\n--- Resultados del baseline ---")
print(f"Baseline MAE:  {baseline_mae:.2f}")
print(f"Baseline RMSE: {baseline_rmse:.2f}")

print("\nEntrenando modelo...")

pipeline.fit(X_train, y_train)

print("Entrenamiento terminado.")

# Predicciones
predictions = pipeline.predict(X_test)

# Métricas
mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)

print("\n--- Resultados del modelo ---")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Guardar modelo
joblib.dump(pipeline, MODEL_PATH)

print(f"\nModelo guardado en: {MODEL_PATH}")