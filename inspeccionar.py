import joblib
from pathlib import Path

for archivo in Path("models").glob("*.joblib"):
    print("\n" + "=" * 45)
    print("ARCHIVO:", archivo.name)

    modelo = joblib.load(archivo)

    if isinstance(modelo, dict):
        print("Tipo: Diccionario")
        for clave, valor in modelo.items():
            print(f"\n{clave}: {type(valor).__name__}")
            print("Características:", getattr(
                valor, "feature_names_in_", "No disponibles"
            ))
    else:
        print("Tipo:", type(modelo).__name__)
        print("Características:", getattr(
            modelo, "feature_names_in_", "No disponibles"
        ))
        print("Número de variables:", getattr(
            modelo, "n_features_in_", "No disponible"
        ))
