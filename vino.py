"""
Lógica compartida entre el cuaderno (entrenamiento) y la app Streamlit (despliegue).

Mantener todo el preprocesamiento dentro de un Pipeline de scikit-learn garantiza que:
  * el escalado se ajusta SOLO con datos de entrenamiento (req. 4.6), y
  * un registro nuevo ingresado en el dashboard recibe exactamente el mismo
    tratamiento que los datos de entrenamiento (req. 9.3).

Conjunto de datos: UCI "Wine Quality" (Cortez et al., 2009): vinos tinto y blanco
«Vinho Verde» de Portugal. DOI del conjunto: https://doi.org/10.24432/C56S3T
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Configuración del grupo  (EDITAR)
# --------------------------------------------------------------------------- #
GRUPO = 1          # <-- número de su grupo: es la semilla aleatoria de TODO el proyecto
SEED = GRUPO

RAIZ = Path(__file__).resolve().parent
DATA_DIR = RAIZ / "data"
ART_DIR = RAIZ / "artefactos"

# Criterio de éxito (req. 1.5): se define ANTES de experimentar y no se cambia
# sin registrarlo en el cuaderno (req. 3.6).
RECALL_OBJ = 0.60       # recall de la clase "calidad alta" >= 0,60
PRECISION_MIN = 0.40    # y precisión de la clase "calidad alta" >= 0,40 (evita listas de prioridad inútiles)

# --------------------------------------------------------------------------- #
# Variables
# --------------------------------------------------------------------------- #
TARGET = "CALIDAD_ALTA"      # 1 = QUALITY >= CORTE_CALIDAD
QUALITY = "QUALITY"          # puntaje sensorial 0-10 (SOLO descriptivo: nunca es predictora)
CORTE_CALIDAD = 7

FISICOQUIMICAS = ["FIXED_ACIDITY", "VOLATILE_ACIDITY", "CITRIC_ACID", "RESIDUAL_SUGAR", "CHLORIDES",
                  "FREE_SO2", "TOTAL_SO2", "DENSITY", "PH", "SULPHATES", "ALCOHOL"]
FEATURES_BASE = ["TIPO"] + FISICOQUIMICAS            # TIPO: 0 = tinto, 1 = blanco
NOMBRES_ORIGINALES = {  # nombre de columna en los csv de UCI -> nombre interno
    "fixed acidity": "FIXED_ACIDITY", "volatile acidity": "VOLATILE_ACIDITY", "citric acid": "CITRIC_ACID",
    "residual sugar": "RESIDUAL_SUGAR", "chlorides": "CHLORIDES", "free sulfur dioxide": "FREE_SO2",
    "total sulfur dioxide": "TOTAL_SO2", "density": "DENSITY", "ph": "PH", "sulphates": "SULPHATES",
    "alcohol": "ALCOHOL", "quality": QUALITY,
}

# Decisión de preparación B (req. 3.5): DENSITY es casi una combinación de alcohol y azúcar
# (correlación ≈ -0,69 con ALCOHOL y 0,55 con RESIDUAL_SUGAR) y reparte la importancia entre variables
# redundantes. Se compara con/sin ella en el cuaderno (celda 16).
REDUNDANTES = ["DENSITY"]
FEATURES_MODELO = [c for c in FEATURES_BASE if c not in REDUNDANTES]

NUEVAS = ["ACIDEZ_TOTAL", "RATIO_SO2_LIBRE", "SO2_COMBINADO", "RATIO_AZUCAR_ALCOHOL", "RATIO_SULF_CLORUROS"]

DESCRIPCIONES = {
    "TIPO": ("categórica binaria", "Tipo de vino (0 = tinto, 1 = blanco); se agrega al unir los dos archivos de UCI"),
    "FIXED_ACIDITY": ("numérica", "Acidez fija (ácido tartárico, g/dm³)"),
    "VOLATILE_ACIDITY": ("numérica", "Acidez volátil (ácido acético, g/dm³)"),
    "CITRIC_ACID": ("numérica", "Ácido cítrico (g/dm³)"),
    "RESIDUAL_SUGAR": ("numérica", "Azúcar residual tras la fermentación (g/dm³)"),
    "CHLORIDES": ("numérica", "Cloruros, sal (g/dm³)"),
    "FREE_SO2": ("numérica", "Dióxido de azufre libre (mg/dm³)"),
    "TOTAL_SO2": ("numérica", "Dióxido de azufre total (mg/dm³)"),
    "DENSITY": ("numérica", "Densidad (g/cm³)"),
    "PH": ("numérica", "pH"),
    "SULPHATES": ("numérica", "Sulfatos (g/dm³)"),
    "ALCOHOL": ("numérica", "Grado alcohólico (% vol.)"),
    QUALITY: ("ordinal (solo descriptiva)", "Puntaje sensorial 0–10: mediana de ≥ 3 catadores expertos"),
    TARGET: ("objetivo", f"1 = calidad alta (QUALITY ≥ {CORTE_CALIDAD}), 0 = calidad estándar o inferior"),
}

RANGOS = {  # validación de entradas del dashboard (req. 9.4): holgados respecto de lo observado en UCI
    "TIPO": (0, 1),
    "FIXED_ACIDITY": (3, 20), "VOLATILE_ACIDITY": (0.05, 2.5), "CITRIC_ACID": (0, 2),
    "RESIDUAL_SUGAR": (0, 70), "CHLORIDES": (0.005, 0.7), "FREE_SO2": (0, 300), "TOTAL_SO2": (1, 500),
    "DENSITY": (0.98, 1.05), "PH": (2.5, 4.5), "SULPHATES": (0.1, 2.5), "ALCOHOL": (7, 16),
}
ENTEROS = ["TIPO"]


# --------------------------------------------------------------------------- #
# Carga de datos
# --------------------------------------------------------------------------- #
def _leer_csv(ruta: Path) -> pd.DataFrame:
    df = pd.read_csv(ruta, sep=";")          # los archivos de UCI usan «;»
    if df.shape[1] == 1:
        df = pd.read_csv(ruta, sep=",")
    df.columns = [NOMBRES_ORIGINALES.get(str(c).strip().lower(), str(c).strip().upper()) for c in df.columns]
    return df


def cargar_datos() -> pd.DataFrame:
    """Une winequality-red.csv (TIPO = 0) y winequality-white.csv (TIPO = 1) desde la carpeta data/."""
    tintos, blancos = sorted(DATA_DIR.glob("*red*.csv")), sorted(DATA_DIR.glob("*white*.csv"))
    if not tintos or not blancos:
        raise FileNotFoundError(
            "No encontré los archivos del dataset en data/. Descargue Wine Quality desde UCI "
            "(https://doi.org/10.24432/C56S3T) y copie winequality-red.csv y winequality-white.csv a la carpeta data/."
        )
    partes = []
    for tipo, archivo in ((0, tintos[0]), (1, blancos[0])):
        d = _leer_csv(archivo)
        d.insert(0, "TIPO", tipo)
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    faltan = [c for c in FEATURES_BASE + [QUALITY] if c not in df.columns]
    if faltan:
        raise ValueError(f"Al dataset le faltan columnas esperadas: {faltan}")
    df = df[FEATURES_BASE + [QUALITY]].apply(pd.to_numeric, errors="raise")
    df[TARGET] = (df[QUALITY] >= CORTE_CALIDAD).astype(int)
    return df.reset_index(drop=True)


def muestra_estratificada(df: pd.DataFrame, frac: float = 0.8, estrat: str = TARGET, seed: int = SEED) -> pd.DataFrame:
    """Muestra de trabajo (req. 2.7): 80 %, estratificada, semilla = número de grupo."""
    idx, _ = train_test_split(df.index, train_size=frac, stratify=df[estrat], random_state=seed)
    return df.loc[idx].sort_index()


# --------------------------------------------------------------------------- #
# Calidad de datos
# --------------------------------------------------------------------------- #
def tabla_variables(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for c in df.columns:
        tipo, desc = DESCRIPCIONES.get(c, ("", ""))
        filas.append({"variable": c, "tipo": tipo, "descripción": desc,
                      "% faltantes": round(df[c].isna().mean() * 100, 2)})
    return pd.DataFrame(filas)


def atipicos_iqr(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    """Valores atípicos por rango intercuartílico: fuera de [Q1 - k·IQR, Q3 + k·IQR]."""
    filas = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        filas.append({"variable": c, "límite_inf": round(lo, 4), "límite_sup": round(hi, 4),
                      "n_atípicos": n, "% atípicos": round(n / len(df) * 100, 2)})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- #
# Preparación e ingeniería de características (funciones SIN estado: no hay fuga)
# --------------------------------------------------------------------------- #
def seleccionar_variables(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return X[cols].copy()


def crear_features(X: pd.DataFrame) -> pd.DataFrame:
    """Variables nuevas propuestas con ayuda de IA (req. 3.4). Operan fila a fila: no aprenden de los datos."""
    X = X.copy()
    # 1) acidez total aproximada = fija + volátil
    X["ACIDEZ_TOTAL"] = X["FIXED_ACIDITY"] + X["VOLATILE_ACIDITY"]
    # 2) fracción del SO2 que está libre (activo como conservante)
    X["RATIO_SO2_LIBRE"] = (X["FREE_SO2"] / X["TOTAL_SO2"].replace(0, np.nan)).clip(0, 1).fillna(0)
    # 3) SO2 combinado = total - libre
    X["SO2_COMBINADO"] = (X["TOTAL_SO2"] - X["FREE_SO2"]).clip(lower=0)
    # 4) azúcar residual por punto de alcohol (dulzor relativo)
    X["RATIO_AZUCAR_ALCOHOL"] = (X["RESIDUAL_SUGAR"] / X["ALCOHOL"].replace(0, np.nan)).fillna(0)
    # 5) sulfatos relativos a cloruros
    X["RATIO_SULF_CLORUROS"] = (X["SULPHATES"] / X["CHLORIDES"].replace(0, np.nan)).clip(0, 100).fillna(0)
    return X


def _todas_las_columnas(df: pd.DataFrame) -> list[str]:
    return list(df.columns)          # función de módulo (no lambda): así el Pipeline se puede serializar con joblib


def construir_preprocesador(variables: list[str] | None = None, con_nuevas: bool = True,
                            escalar: bool = False) -> Pipeline:
    variables = list(variables or FEATURES_MODELO)
    ct = ColumnTransformer(
        [("num", StandardScaler() if escalar else "passthrough", _todas_las_columnas)],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    pasos = [("seleccion", FunctionTransformer(seleccionar_variables, kw_args={"cols": variables}))]
    if con_nuevas:
        pasos.append(("features", FunctionTransformer(crear_features)))
    pasos.append(("columnas", ct))
    return Pipeline(pasos)


def construir_pipeline(modelo, **kw) -> Pipeline:
    prep = construir_preprocesador(**kw)
    return Pipeline(prep.steps + [("modelo", modelo)])


def modelo_base() -> DecisionTreeClassifier:
    """Línea base declarada (req. 4.4): árbol de profundidad 3 con clases balanceadas."""
    return DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED)


def modelo_alternativo(**kw) -> HistGradientBoostingClassifier:
    """Modelo alternativo (req. 4.5): gradient boosting por histogramas."""
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **kw)


def cv5() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# --------------------------------------------------------------------------- #
# Evaluación
# --------------------------------------------------------------------------- #
def proba_oof(pipe, X, y) -> np.ndarray:
    """Probabilidades fuera de muestra (validación cruzada) SOLO sobre entrenamiento."""
    return cross_val_predict(pipe, X, y, cv=cv5(), method="predict_proba")[:, 1]


def elegir_umbral(y, proba, recall_obj: float = RECALL_OBJ) -> float:
    """
    Regla declarada: entre los umbrales que alcanzan el recall objetivo, el de mayor precisión;
    si ninguno lo alcanza, el de mayor F1. Se aplica con probabilidades de validación cruzada
    del conjunto de entrenamiento (nunca del de prueba).
    """
    y = np.asarray(y)
    filas = []
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = proba >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        rec = tp / (tp + fn) if tp + fn else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        filas.append((t, rec, prec, f1))
    tab = pd.DataFrame(filas, columns=["umbral", "recall", "precision", "f1"])
    ok = tab[tab["recall"] >= recall_obj]
    fila = ok.loc[ok["precision"].idxmax()] if len(ok) else tab.loc[tab["f1"].idxmax()]
    return float(fila["umbral"])


def metricas(y, proba, umbral: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= umbral).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "umbral": float(umbral),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_0": float(p[0]), "recall_0": float(r[0]), "f1_0": float(f[0]),
        "precision_1": float(p[1]), "recall_1": float(r[1]), "f1_1": float(f[1]),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def duplicados_entre(A: pd.DataFrame, B: pd.DataFrame) -> int:
    """Número de filas de B cuyo contenido exacto (todas las columnas) también está en A."""
    ha = set(pd.util.hash_pandas_object(A.reset_index(drop=True), index=False))
    hb = pd.util.hash_pandas_object(B.reset_index(drop=True), index=False)
    return int(hb.isin(ha).sum())


def datos_tablero(X: pd.DataFrame) -> pd.DataFrame:
    """Columnas descriptivas que usa el dashboard para filtrar y segmentar."""
    Z = crear_features(X)
    return Z[["TIPO", "ALCOHOL", "VOLATILE_ACIDITY", "RESIDUAL_SUGAR", "TOTAL_SO2", "SULPHATES",
              "PH"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Validación de registros nuevos (dashboard, req. 9.3 y 9.4)
# --------------------------------------------------------------------------- #
def validar_entrada(df_raw: pd.DataFrame, max_filas: int = 20000):
    """
    Devuelve (df_valido, errores, avisos).
    * Falta de columnas, archivo vacío o demasiado grande -> df_valido = None (error fatal).
    * Filas con valores faltantes / no numéricos / fuera de rango -> se excluyen y se informan.
    """
    errores, avisos = [], []
    if df_raw is None or len(df_raw) == 0:
        return None, ["El archivo no contiene filas."], avisos
    if len(df_raw) > max_filas:
        return None, [f"El archivo tiene {len(df_raw):,} filas; el máximo permitido es {max_filas:,}."], avisos

    df = df_raw.copy()
    df.columns = [NOMBRES_ORIGINALES.get(str(c).strip().lower(), str(c).strip().upper().replace(" ", "_"))
                  for c in df.columns]
    faltan = [c for c in FEATURES_MODELO if c not in df.columns]
    if faltan:
        return None, ["Faltan columnas obligatorias: " + ", ".join(faltan) +
                      ". Descargue la plantilla CSV para ver el formato esperado."], avisos
    sobran = [c for c in df.columns if c not in FEATURES_MODELO]
    if sobran:
        avisos.append("Se ignoraron columnas que el modelo no usa: " + ", ".join(sobran[:10]) +
                      ("…" if len(sobran) > 10 else "") + ".")
    df = df[FEATURES_MODELO]
    num = df.apply(pd.to_numeric, errors="coerce")

    malas = pd.Series(False, index=df.index)
    def reportar(mask: pd.Series, msg: str):
        nonlocal malas
        if mask.any():
            filas = [str(i + 1) for i in df.index[mask][:8]]
            errores.append(f"{msg} (fila{'s' if mask.sum() > 1 else ''} {', '.join(filas)}"
                           f"{'…' if mask.sum() > 8 else ''}).")
            malas |= mask

    for c in FEATURES_MODELO:
        reportar(df[c].isna() | (df[c].astype(str).str.strip() == ""), f"Valor faltante en «{c}»")
        reportar(df[c].notna() & num[c].isna() & (df[c].astype(str).str.strip() != ""),
                 f"Valor no numérico en «{c}»")
        lo, hi = RANGOS[c]
        reportar(num[c].notna() & ((num[c] < lo) | (num[c] > hi)), f"«{c}» fuera del rango [{lo}, {hi}]")
        if c in ENTEROS:
            reportar(num[c].notna() & (num[c] % 1 != 0), f"«{c}» debe ser un número entero (0 = tinto, 1 = blanco)")
    # coherencia entre variables: el SO2 libre no puede superar al total
    reportar(num["FREE_SO2"].notna() & num["TOTAL_SO2"].notna() & (num["FREE_SO2"] > num["TOTAL_SO2"]),
             "«FREE_SO2» no puede ser mayor que «TOTAL_SO2»")
    validos = num[~malas]
    if len(validos) == 0:
        errores.append("Ninguna fila es válida: corrija los errores indicados y vuelva a intentar.")
        return None, errores, avisos
    if malas.any():
        avisos.append(f"{int(malas.sum())} fila(s) con errores no se procesaron; se evaluaron {len(validos)}.")
    return validos, errores, avisos


def predecir(pipe, df_valido: pd.DataFrame, umbral: float) -> pd.DataFrame:
    proba = pipe.predict_proba(df_valido)[:, 1]
    out = df_valido.copy()
    out.insert(0, "PROB_CALIDAD_ALTA", np.round(proba, 4))
    out.insert(1, "PREDICCION", np.where(proba >= umbral, "PRIORIZAR: posible calidad alta", "Sin prioridad"))
    return out


# --------------------------------------------------------------------------- #
# Utilidades de guardado
# --------------------------------------------------------------------------- #
def a_python(o):
    if isinstance(o, dict):
        return {str(k): a_python(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [a_python(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return a_python(o.tolist())
    return o


def generar_requirements(ruta: Path) -> str:
    """Escribe requirements.txt con las versiones EXACTAS usadas para entrenar (el .joblib depende de ellas)."""
    from importlib import metadata

    paquetes = ["numpy", "pandas", "scikit-learn", "joblib", "plotly", "streamlit", "matplotlib"]
    lineas = []
    for p in paquetes:
        try:
            lineas.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lineas.append(p)
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return "\n".join(lineas)


def resumen_markdown(m: dict) -> str:
    """Resumen con las cifras clave para copiar al informe."""
    e = m["modelos"][m["elegido"]]["metricas"]
    b = m["modelos"]["base"]["metricas"]
    a = m["modelos"]["alt"]["metricas"]
    cumple = lambda ok: "Sí" if ok else "No"
    ok_r = e["recall_1"] >= m["criterio"]["recall_min"]
    ok_p = e["precision_1"] >= m["criterio"]["precision_min"]
    cm = e["cm"]
    return f"""# Cifras clave para el informe (generado automáticamente)

Grupo {m['grupo']} · semilla {m['semilla']} · muestra {m['n_muestra']:,} · train {m['n_train']:,} · test {m['n_test']:,}

## 5.1 Comparación en el conjunto de prueba
| Métrica (clase 1 = calidad alta) | Línea base | Alternativo |
|---|---|---|
| Umbral (elegido con CV en train) | {b['umbral']:.2f} | {a['umbral']:.2f} |
| Recall | {b['recall_1']:.3f} | {a['recall_1']:.3f} |
| Precisión | {b['precision_1']:.3f} | {a['precision_1']:.3f} |
| F1 | {b['f1_1']:.3f} | {a['f1_1']:.3f} |
| ROC-AUC | {b['roc_auc']:.3f} | {a['roc_auc']:.3f} |
| PR-AUC | {b['pr_auc']:.3f} | {a['pr_auc']:.3f} |

Modelo elegido: **{m['modelos'][m['elegido']]['nombre']}**

## 5.2 Matriz de confusión del elegido (filas = real, columnas = predicho)
| | Pred. 0 | Pred. 1 |
|---|---|---|
| Real 0 | {cm[0][0]} | {cm[0][1]} |
| Real 1 | {cm[1][0]} | {cm[1][1]} |

Clase 0: precisión {e['precision_0']:.3f}, recall {e['recall_0']:.3f}, F1 {e['f1_0']:.3f}
Clase 1: precisión {e['precision_1']:.3f}, recall {e['recall_1']:.3f}, F1 {e['f1_1']:.3f}

## 6.1 Criterio de éxito (definido en 1.5)
| Criterio | Umbral | Obtenido | ¿Cumple? |
|---|---|---|---|
| Recall clase calidad alta | ≥ {m['criterio']['recall_min']:.2f} | {e['recall_1']:.3f} | {cumple(ok_r)} |
| Precisión clase calidad alta | ≥ {m['criterio']['precision_min']:.2f} | {e['precision_1']:.3f} | {cumple(ok_p)} |

## Hiperparámetros elegidos (4.5)
{json.dumps(m['hiperparametros'], ensure_ascii=False, indent=2)}

## Variables más importantes (permutación, ROC-AUC en test)
""" + "\n".join(f"{i+1}. {d['variable']}: {d['importancia']:.4f}" for i, d in enumerate(m["importancias"][:8])) + "\n"
