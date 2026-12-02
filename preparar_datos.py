
import pandas as pd

# Cargar base de datos original
df = pd.read_csv("data/clientes_telecom.csv")

print("========== DATOS ORIGINALES ==========")
print("Registros:", len(df))

# Eliminar registros completamente duplicados
df = df.drop_duplicates()

# Corregir edades imposibles
df.loc[(df["edad"] <= 0) | (df["edad"] > 100), "edad"] = None

# Corregir montos de factura inválidos
df.loc[df["monto_factura"] <= 0, "monto_factura"] = None

# Guardar nueva base de datos
df.to_csv("data/clientes_telecom_limpio.csv", index=False)

print("\n========== RESULTADO ==========")
print("Registros finales:", len(df))
print("Duplicados restantes:", df.duplicated().sum())

print("\nValores faltantes:")
print(df.isnull().sum())

print("\nDistribución de abandono:")
print(df["se_fue"].value_counts())

print("\nArchivo limpio guardado correctamente.")
