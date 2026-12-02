
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    classification_report,
    silhouette_score
)


# ==================================================
# 1. CONFIGURACION
# ==================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/clientes_telecom_limpio.csv")

# Normalizar particiones
df["particion"] = (
    df["particion"].astype(str).str.strip().str.lower()
)

# Normalizar variables categoricas
df["departamento"] = (
    df["departamento"].astype("string")
    .str.strip().str.lower()
    .replace({"cuzco": "cusco"})
    .str.title()
)

df["tipo_plan"] = (
    df["tipo_plan"].astype("string")
    .str.strip().str.lower()
    .replace({
        "pre-pago": "prepago",
        "postpago basico": "postpago básico"
    })
    .str.title()
)

df["metodo_pago"] = (
    df["metodo_pago"].astype("string")
    .str.strip().str.title()
)

# Convertir valores faltantes de pandas a NaN
for col in df.columns:
    if isinstance(df[col].dtype, pd.StringDtype):
        df[col] = df[col].astype(object)
        df[col] = df[col].where(pd.notna(df[col]), np.nan)

# Comprobar particiones
if not {"train", "test"}.issubset(set(df["particion"].unique())):
    raise ValueError(
        "El CSV debe contener particiones train y test."
    )

train = df["particion"] == "train"
test = df["particion"] == "test"

if train.sum() == 0 or test.sum() == 0:
    raise ValueError("No hay registros suficientes para entrenar y probar.")

resultados = {}


# ==================================================
# 2. FUNCION DE PREPROCESAMIENTO
# ==================================================

def crear_preprocesador(X, escalar=False):

    numericas = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categoricas = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    transformaciones = []

    if numericas:
        pasos_num = [
            ("imputar", SimpleImputer(strategy="median"))
        ]

        if escalar:
            pasos_num.append(
                ("escalar", StandardScaler())
            )

        transformaciones.append((
            "numericas",
            Pipeline(pasos_num),
            numericas
        ))

    if categoricas:
        transformaciones.append((
            "categoricas",
            Pipeline([
                ("imputar", SimpleImputer(strategy="most_frequent")),
                ("codificar", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categoricas
        ))

    if not transformaciones:
        raise ValueError("No existen variables para entrenar el modelo.")

    return ColumnTransformer(transformaciones)


# ==================================================
# 3. FUNCION DE EVALUACION DE CLASIFICACION
# ==================================================

def evaluar_clasificacion(nombre, modelo):

    X_train = X_clf.loc[train]
    X_test = X_clf.loc[test]

    y_train = y_clf.loc[train]
    y_test = y_clf.loc[test]

    modelo.fit(X_train, y_train)

    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)

    prob_test = modelo.predict_proba(X_test)[:, 1]

    acc_train = accuracy_score(y_train, pred_train)
    acc_test = accuracy_score(y_test, pred_test)

    metricas = {
        "accuracy_train": float(acc_train),
        "accuracy_test": float(acc_test),
        "error_train": float(1 - acc_train),
        "error_test": float(1 - acc_test),
        "precision_test": float(
            precision_score(y_test, pred_test, zero_division=0)
        ),
        "recall_test": float(
            recall_score(y_test, pred_test, zero_division=0)
        ),
        "f1_test": float(
            f1_score(y_test, pred_test, zero_division=0)
        ),
        "auc_test": float(
            roc_auc_score(y_test, prob_test)
        ),
        "matriz_confusion": confusion_matrix(
            y_test, pred_test
        ).tolist()
    }

    resultados[nombre] = metricas

    print(f"\n========== {nombre.upper()} ==========")
    print(f"Accuracy entrenamiento: {acc_train:.4f}")
    print(f"Accuracy prueba: {acc_test:.4f}")
    print(f"Error entrenamiento: {1 - acc_train:.4f}")
    print(f"Error prueba: {1 - acc_test:.4f}")
    print(f"Precision: {metricas['precision_test']:.4f}")
    print(f"Recall: {metricas['recall_test']:.4f}")
    print(f"F1: {metricas['f1_test']:.4f}")
    print(f"AUC: {metricas['auc_test']:.4f}")

    print("Matriz de confusion:")
    print(confusion_matrix(y_test, pred_test))

    print(classification_report(
        y_test, pred_test, zero_division=0
    ))

    joblib.dump(modelo, f"models/{nombre}.joblib")


# ==================================================
# 4. VARIABLES PARA CLASIFICACION
# ==================================================

excluir = [
    "id_cliente",
    "fecha_alta",
    "particion"
]

X_clf = df.drop(
    columns=excluir + ["se_fue"]
)

y_clf = df["se_fue"]

if y_clf.nunique() != 2:
    raise ValueError("La variable se_fue debe tener dos clases.")

# ==================================================
# 5. MODELO 1: ARBOL DE DECISION
# ==================================================

arbol = Pipeline([
    ("preprocesamiento", crear_preprocesador(X_clf.loc[train])),
    ("modelo", DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    ))
])

evaluar_clasificacion("arbol_decision", arbol)


# ==================================================
# 6. MODELO 2: GRADIENT BOOSTING
# ==================================================

boosting = Pipeline([
    ("preprocesamiento", crear_preprocesador(X_clf.loc[train])),
    ("modelo", GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    ))
])

evaluar_clasificacion("gradient_boosting", boosting)


# ==================================================
# 7. MODELO 3: ARBOL DE REGRESION
# ==================================================

# Predecir el monto de factura.
# Se excluyen registros sin valor conocido.

df_reg = df[
    df["monto_factura"].notna() &
    df["particion"].isin(["train", "test"])
].copy()

X_reg = df_reg.drop(columns=[
    "id_cliente",
    "fecha_alta",
    "particion",
    "monto_factura",
    "se_fue"
])

y_reg = df_reg["monto_factura"]

mask_train = df_reg["particion"] == "train"
mask_test = df_reg["particion"] == "test"

X_reg_train = X_reg.loc[mask_train]
X_reg_test = X_reg.loc[mask_test]

y_reg_train = y_reg.loc[mask_train]
y_reg_test = y_reg.loc[mask_test]

if len(y_reg_train) == 0 or len(y_reg_test) == 0:
    raise ValueError("No hay suficientes facturas para entrenar la regresion.")

if (y_reg_train < 0).any():
    raise ValueError(
        "Hay montos negativos. Revisa monto_factura antes de aplicar logaritmo."
    )

# Preprocesamiento y arbol de regresion
pipeline_reg = Pipeline([
    ("preprocesamiento", crear_preprocesador(X_reg_train)),
    ("modelo", DecisionTreeRegressor(
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    ))
])

# Transformacion logaritmica del objetivo
regresor = TransformedTargetRegressor(
    regressor=pipeline_reg,
    func=np.log1p,
    inverse_func=np.expm1,
    check_inverse=False
)

regresor.fit(X_reg_train, y_reg_train)

pred_reg_train = regresor.predict(X_reg_train)
pred_reg_test = regresor.predict(X_reg_test)

# Modelo base: predecir siempre el promedio del entrenamiento
pred_base = np.full(
    len(y_reg_test),
    y_reg_train.mean()
)

metricas_reg = {
    "mae_train": float(
        mean_absolute_error(y_reg_train, pred_reg_train)
    ),
    "mae_test": float(
        mean_absolute_error(y_reg_test, pred_reg_test)
    ),
    "rmse_train": float(
        np.sqrt(mean_squared_error(y_reg_train, pred_reg_train))
    ),
    "rmse_test": float(
        np.sqrt(mean_squared_error(y_reg_test, pred_reg_test))
    ),
    "r2_test": float(
        r2_score(y_reg_test, pred_reg_test)
    ),
    "mae_base_test": float(
        mean_absolute_error(y_reg_test, pred_base)
    ),
    "r2_base_test": float(
        r2_score(y_reg_test, pred_base)
    ),
    "registros_train": int(len(y_reg_train)),
    "registros_test": int(len(y_reg_test))
}

resultados["arbol_regresion"] = metricas_reg

print("\n========== ARBOL DE REGRESION ==========")

for nombre, valor in metricas_reg.items():
    if isinstance(valor, float):
        print(f"{nombre}: {valor:.4f}")
    else:
        print(f"{nombre}: {valor}")

joblib.dump(regresor, "models/arbol_regresion.joblib")


# ==================================================
# 8. MODELO 4: K-MEANS
# ==================================================

columnas_kmeans = [
    "edad",
    "consumo_datos_mb",
    "minutos_llamadas",
    "recargas_mes",
    "monto_factura",
    "velocidad_mbps",
    "caidas_red_mes",
    "llamadas_soporte",
    "satisfaccion"
]

X_kmeans = df[columnas_kmeans].copy()

X_k_train = X_kmeans.loc[train]
X_k_test = X_kmeans.loc[test]

pre_kmeans = crear_preprocesador(
    X_k_train,
    escalar=True
)

# Transformar los datos usando el entrenamiento
k_train = pre_kmeans.fit_transform(X_k_train)
k_test = pre_kmeans.transform(X_k_test)

# Buscar el mejor numero de clusters usando Silhouette
mejor_k = None
mejor_silhouette = -1

max_k = min(6, len(X_k_train) - 1)

for k in range(2, max_k + 1):

    modelo_prueba = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    etiquetas = modelo_prueba.fit_predict(k_train)

    if len(np.unique(etiquetas)) < 2:
        continue

    if len(np.unique(etiquetas)) >= len(etiquetas):
        continue

    sil = silhouette_score(k_train, etiquetas)

    print(f"K={k} | Silhouette entrenamiento: {sil:.4f}")

    if sil > mejor_silhouette:
        mejor_silhouette = sil
        mejor_k = k

if mejor_k is None:
    raise ValueError(
        "No fue posible encontrar una cantidad valida de clusters."
    )

print(f"\nNumero de clusters seleccionado: {mejor_k}")

kmeans = KMeans(
    n_clusters=mejor_k,
    n_init=10,
    random_state=42
)

clusters_train = kmeans.fit_predict(k_train)
clusters_test = kmeans.predict(k_test)

# Evaluacion Silhouette con validaciones
def calcular_silhouette(datos, etiquetas):

    cantidad = len(np.unique(etiquetas))

    if cantidad < 2 or cantidad >= len(etiquetas):
        return None

    return float(
        silhouette_score(datos, etiquetas)
    )

sil_train = calcular_silhouette(
    k_train,
    clusters_train
)

sil_test = calcular_silhouette(
    k_test,
    clusters_test
)

distribucion_train = {
    str(k): int(v)
    for k, v in pd.Series(clusters_train)
    .value_counts().sort_index().items()
}

distribucion_test = {
    str(k): int(v)
    for k, v in pd.Series(clusters_test)
    .value_counts().sort_index().items()
}

metricas_kmeans = {
    "clusters": int(mejor_k),
    "silhouette_train": sil_train,
    "silhouette_test": sil_test,
    "distribucion_train": distribucion_train,
    "distribucion_test": distribucion_test
}

resultados["kmeans"] = metricas_kmeans

print("\n========== K-MEANS ==========")
print("Clusters seleccionados:", mejor_k)
print("Silhouette entrenamiento:", sil_train)
print("Silhouette prueba:", sil_test)
print("Distribucion entrenamiento:", distribucion_train)
print("Distribucion prueba:", distribucion_test)

# Guardar modelo y preprocesador
joblib.dump(
    {
        "preprocesador": pre_kmeans,
        "modelo": kmeans
    },
    "models/kmeans.joblib"
)

# Guardar segmento correcto de cada cliente
segmentos = df[["id_cliente", "particion"]].copy()
segmentos["cluster"] = -1

segmentos.loc[train, "cluster"] = clusters_train
segmentos.loc[test, "cluster"] = clusters_test

segmentos["cluster"] = segmentos["cluster"].astype(int)

segmentos.to_csv(
    "results/segmentos_clientes.csv",
    index=False
)


# ==================================================
# 9. GUARDAR RESULTADOS
# ==================================================

with open(
    "results/metricas_modelos.json",
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        resultados,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\n========================================")
print("ENTRENAMIENTO FINALIZADO")
print("Modelos guardados en /models")
print("Metricas guardadas en /results")
print("========================================")
