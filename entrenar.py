import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Cargar el dataset
print("📂 1. Cargando dataset de sensores industriales...")

df = pd.read_csv("sensores_planta.csv")

print(f"Registros originales: {len(df)}")

# 2. Limpiar los datos
df = df.dropna()

print(f"Registros después de la limpieza: {len(df)}")

# 3. Validar las columnas
columnas_requeridas = [
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
    "estado"
]

if not all(col in df.columns for col in columnas_requeridas):
    raise ValueError("El dataset no contiene las columnas requeridas.")

# 4. Definir entradas y variable objetivo
X = df[[
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi"
]]

y = df["estado"]

# 5. Dividir los datos: 80% entrenamiento y 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Registros de entrenamiento: {len(X_train)}")
print(f"Registros de prueba: {len(X_test)}")

# 6. Entrenar el modelo
print("\n🧠 2. Entrenando RandomForestClassifier...")

modelo = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

modelo.fit(X_train, y_train)

# 7. Evaluar la precisión
y_pred = modelo.predict(X_test)

precision = accuracy_score(y_test, y_pred)

print("\n📊 3. Evaluación del modelo")
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

if precision >= 0.80:
    print("✅ El modelo cumple con la precisión requerida.")
else:
    print("⚠️ El modelo no alcanza la precisión requerida.")

# 8. Exportar el modelo entrenado
joblib.dump(modelo, "modelo_mantenimiento.pkl")

print("\n💾 4. Modelo exportado correctamente.")
print("✅ Archivo generado: modelo_mantenimiento.pkl")