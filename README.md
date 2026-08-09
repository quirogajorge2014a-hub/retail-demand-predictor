# Retail Demand Predictor

Proyecto de Machine Learning orientado a predicción de demanda en retail, desarrollado con datos públicos de ventas de Corporación Favorita en Ecuador.

## Objetivo

Construir un modelo capaz de estimar ventas futuras a partir de variables como:

- tienda
- familia de producto
- promociones
- fecha
- día de la semana

El proyecto incluye análisis de datos, feature engineering, entrenamiento, evaluación, predicción y exposición del modelo mediante una API REST.

## Dataset

Se utilizó el dataset público:

**Store Sales - Time Series Forecasting**

El conjunto de datos contiene información histórica de ventas de tiendas Favorita en Ecuador.

Principales variables:

- `store_nbr`: identificador de tienda
- `family`: familia de producto
- `sales`: ventas registradas
- `onpromotion`: productos en promoción
- `date`: fecha de registro

Los archivos originales no se incluyen en el repositorio debido a su tamaño.

## Tecnologías

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- FastAPI
- Uvicorn
- Pytest
- Joblib

## Flujo del proyecto

```text
Datos históricos
      ↓
Exploración de datos
      ↓
Feature Engineering
      ↓
División temporal
      ↓
Baseline
      ↓
Random Forest
      ↓
Evaluación
      ↓
Modelo guardado
      ↓
FastAPI
      ↓
Predicción