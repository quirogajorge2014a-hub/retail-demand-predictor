import pandas as pd
import matplotlib.pyplot as plt

# Ruta del archivo
DATA_PATH = "data/raw/train.csv"

# Cargar todo el dataset
df = pd.read_csv(DATA_PATH)

# Convertir la columna date a fecha
df["date"] = pd.to_datetime(df["date"])

# Crear nuevas características a partir de la fecha
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek

# Mostrar primeras filas
print("\n--- Primeras filas ---")
print(df.head())

# Mostrar dimensiones
print("\n--- Dimensiones del dataset ---")
print(df.shape)

# Mostrar columnas
print("\n--- Columnas ---")
print(df.columns.tolist())

# Mostrar tipos de datos
print("\n--- Tipos de datos ---")
print(df.dtypes)

# Mostrar estadísticas de ventas
print("\n--- Estadísticas de ventas ---")
print(df["sales"].describe())

# Mostrar nuevas características creadas
print("\n--- Datos con nuevas características ---")
print(
    df[
        ["date", "year", "month", "day", "day_of_week"]
    ].head()
)

# Analizar promociones
print("\n--- Valores de onpromotion ---")
print(df["onpromotion"].describe())

print("\n--- Ventas promedio según promociones ---")

promotion_analysis = (
    df.groupby("onpromotion")["sales"]
    .mean()
    .sort_index()
    .head(15)
)

print(promotion_analysis)

# Crear gráfico
promotion_analysis.plot(kind="bar")

plt.title("Ventas promedio según productos en promoción")
plt.xlabel("Cantidad de productos en promoción")
plt.ylabel("Ventas promedio")
plt.tight_layout()

plt.show()