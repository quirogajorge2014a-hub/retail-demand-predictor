import pandas as pd
import joblib

MODEL_PATH = "models/retail_model.joblib"

# Cargar modelo entrenado
model = joblib.load(MODEL_PATH)

# Ejemplo de una nueva observación
new_data = pd.DataFrame(
    [
        {
            "store_nbr": 1,
            "family": "BEVERAGES",
            "onpromotion": 10,
            "year": 2017,
            "month": 8,
            "day": 10,
            "day_of_week": 3,
        }
    ]
)

prediction = model.predict(new_data)

print("\n--- Predicción de demanda ---")
print(f"Ventas estimadas: {prediction[0]:.2f}")