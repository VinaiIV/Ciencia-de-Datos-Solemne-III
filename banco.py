"""
Lógica compartida entre el cuaderno (entrenamiento) y la app Streamlit (despliegue).

Todo el preprocesamiento vive dentro de un Pipeline de scikit-learn:
  * codificación y escalado se ajustan SOLO con datos de entrenamiento (req. 4.6), y
  * un registro nuevo ingresado en el dashboard recibe el mismo tratamiento (req. 9.3).

Conjunto de datos: UCI "Bank Marketing" (id 222): campañas de marketing telefónico de un banco portugués.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Configuración del grupo  (EDITAR)
# --------------------------------------------------------------------------- #
GRUPO = 1          # <-- número de su grupo: es la semilla aleatoria de TODO el proyecto
SEED = GRUPO

RAIZ = Path(__file__).resolve().parent
DATA_DIR = RAIZ / "data"
ART_DIR = RAIZ / "artefactos"

CITA = ("Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5K306")
CITA_ARTICULO = ("Moro, S., Laureano, R., & Cortez, P. (2011). Using Data Mining for Bank Direct Marketing: An Application "
                 "of the CRISP-DM Methodology. Proceedings of the European Simulation and Modelling Conference "
                 "(ESM'2011), pp. 117-121, Guimarães, Portugal. EUROSIS.")

# Criterio de éxito (req. 1.5): se define ANTES de experimentar; no se cambia sin registrarlo (req. 3.6).
RECALL_OBJ = 0.60       # recall de la clase "suscribe" >= 0,60
PRECISION_MIN = 0.25    # precisión >= 0,25, es decir, al menos ~2 veces la tasa base (~11,7 %) de llamar al azar

# --------------------------------------------------------------------------- #
# Variables
# --------------------------------------------------------------------------- #
TARGET = "suscribe"      # 1 si el cliente contrata el depósito a plazo (variable y del dataset)
NUMERICAS = ["age", "balance", "day", "pdays", "previous"]
CATEGORIAS = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed",
            "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["failure", "other", "success", "unknown"],
}
CAT_COLS = list(CATEGORIAS)
FEATURES_TODAS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day",
                  "month", "duration", "campaign", "pdays", "previous", "poutcome"]
# Variables NO disponibles antes de llamar (req. 4.6): duration se conoce solo al terminar la llamada
# (UCI recomienda descartarla para un modelo realista) y campaign cuenta también el contacto actual.
EXCLUIDAS = ["duration", "campaign"]
FEATURES_MODELO = [c for c in FEATURES_TODAS if c not in EXCLUIDAS]
NUEVAS = ["CONTACTADO_ANTES", "LOG_SALDO", "NUM_PRESTAMOS", "MES_NUM", "SALDO_NEGATIVO"]

INFO = {  # (unidad, tipo, descripción)
    "age": ("años", "numérica", "Edad del cliente"),
    "job": ("", "categórica", "Tipo de empleo (12 categorías, incluye «unknown»)"),
    "marital": ("", "categórica", "Estado civil (divorced incluye viudos)"),
    "education": ("", "categórica", "Nivel educativo (primary, secondary, tertiary, unknown)"),
    "default": ("", "binaria", "¿Tiene crédito en mora?"),
    "balance": ("euros", "numérica", "Saldo anual promedio"),
    "housing": ("", "binaria", "¿Tiene crédito hipotecario?"),
    "loan": ("", "binaria", "¿Tiene crédito personal?"),
    "contact": ("", "categórica", "Medio del último contacto (cellular, telephone, unknown)"),
    "day": ("día del mes", "numérica", "Día del mes del último contacto"),
    "month": ("", "categórica", "Mes del último contacto"),
    "duration": ("segundos", "numérica", "Duración del último contacto (NO se conoce antes de llamar)"),
    "campaign": ("contactos", "numérica", "N.º de contactos en esta campaña, incluye el último"),
    "pdays": ("días", "numérica", "Días desde el contacto de la campaña anterior (-1 = no contactado antes)"),
    "previous": ("contactos", "numérica", "N.º de contactos antes de esta campaña"),
    "poutcome": ("", "categórica", "Resultado de la campaña anterior"),
    "suscribe": ("", "objetivo", "1 = contrata el depósito a plazo, 0 = no (variable «y» de UCI)"),
}

# Etiquetas en español para mostrar en el dashboard
ES = {
    "job": {"admin.": "Administrativo", "blue-collar": "Obrero", "entrepreneur": "Empresario", "housemaid": "Empleada doméstica",
            "management": "Gerencia", "retired": "Jubilado", "self-employed": "Independiente", "services": "Servicios",
            "student": "Estudiante", "technician": "Técnico", "unemployed": "Desempleado", "unknown": "Desconocido"},
    "marital": {"divorced": "Divorciado/viudo", "married": "Casado", "single": "Soltero"},
    "education": {"primary": "Primaria", "secondary": "Secundaria", "tertiary": "Superior", "unknown": "Desconocida"},
    "default": {"no": "No", "yes": "Sí"}, "housing": {"no": "No", "yes": "Sí"}, "loan": {"no": "No", "yes": "Sí"},
    "contact": {"cellular": "Celular", "telephone": "Teléfono fijo", "unknown": "Desconocido"},
    "month": {"jan": "Ene", "feb": "Feb", "mar": "Mar", "apr": "Abr", "may": "May", "jun": "Jun", "jul": "Jul",
              "aug": "Ago", "sep": "Sep", "oct": "Oct", "nov": "Nov", "dec": "Dic"},
    "poutcome": {"failure": "Fracaso", "other": "Otro", "success": "Éxito", "unknown": "Sin campaña previa/desconocido"},
}

RANGOS = {  # validación de entradas del dashboard (req. 9.4)
    "age": (18, 100), "balance": (-100_000, 10_000_000), "day": (1, 31), "pdays": (-1, 1000), "previous": (0, 300),
}
ENTEROS = ["age", "day", "pdays", "previous"]


# --------------------------------------------------------------------------- #
# Carga de datos
# --------------------------------------------------------------------------- #
def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"day_of_week": "day", "y": TARGET})
    for c in CAT_COLS:  # ucimlrepo entrega «unknown» como valor faltante; el CSV lo trae como texto
        if c in df.columns:
            df[c] = df[c].astype("object").where(df[c].notna(), "unknown").astype(str).str.strip().str.lower()
    return df


def cargar_datos(fuente: str = "auto") -> pd.DataFrame:
    """
    Carga Bank Marketing (UCI id 222).
    fuente="auto": usa data/bank-full.csv si existe; si no, lo descarga con ucimlrepo (fetch_ucirepo(id=222)).
    fuente="ucimlrepo": fuerza la descarga con ucimlrepo.
    """
    DATA_DIR.mkdir(exist_ok=True)
    local = DATA_DIR / "bank-full.csv"
    if fuente == "auto" and local.exists():
        df = pd.read_csv(local, sep=";")
    else:
        try:
            from ucimlrepo import fetch_ucirepo

            ds = fetch_ucirepo(id=222)
            df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        except Exception as e:
            raise FileNotFoundError(
                "No encontré los datos. Instale `pip install ucimlrepo` y habilite internet, o copie bank-full.csv "
                "(de https://doi.org/10.24432/C5K306) dentro de la carpeta data/. "
                f"Detalle: {e}")
    df = _normalizar(df)
    faltan = [c for c in FEATURES_TODAS + [TARGET] if c not in df.columns]
    if faltan:
        raise ValueError(f"Al dataset le faltan columnas esperadas: {faltan}")
    df = df[FEATURES_TODAS + [TARGET]].copy()
    df[TARGET] = df[TARGET].map({"yes": 1, "no": 0, 1: 1, 0: 0}).astype("Int64")
    if df[TARGET].isna().any():
        raise ValueError("La variable objetivo debe ser yes/no.")
    df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True)


def estrato(df: pd.DataFrame) -> pd.Series:
    """Estrato = objetivo × resultado de la campaña anterior (poutcome)."""
    return df[TARGET].astype(str) + "_" + df["poutcome"].astype(str)


def muestra_estratificada(df: pd.DataFrame, frac: float = 0.8, seed: int = SEED) -> pd.DataFrame:
    """Muestra de trabajo (req. 2.7): 80 %, estratificada por objetivo × poutcome, semilla = número de grupo."""
    idx, _ = train_test_split(df.index, train_size=frac, stratify=estrato(df), random_state=seed)
    return df.loc[idx].sort_index()


# --------------------------------------------------------------------------- #
# Calidad de datos
# --------------------------------------------------------------------------- #
def tabla_variables(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for c in df.columns:
        un, tipo, desc = INFO.get(c, ("", "", ""))
        filas.append({"variable": c, "unidad": un, "tipo": tipo, "descripción": desc,
                      "% faltantes": round(df[c].isna().mean() * 100, 2),
                      "% «unknown»": round((df[c] == "unknown").mean() * 100, 2) if c in CAT_COLS else 0.0})
    return pd.DataFrame(filas)


def atipicos_iqr(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    filas = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        filas.append({"variable": c, "límite_inf": round(lo, 1), "límite_sup": round(hi, 1),
                      "n_atípicos": n, "% atípicos": round(n / len(df) * 100, 2)})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- #
# Preparación e ingeniería de características (funciones SIN estado: no hay fuga)
# --------------------------------------------------------------------------- #
def seleccionar_variables(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return X[cols].copy()


def crear_features(X: pd.DataFrame) -> pd.DataFrame:
    """Variables nuevas propuestas con ayuda de IA (req. 3.4)."""
    X = X.copy()
    # 1) ¿fue contactado en una campaña anterior? (pdays = -1 significa que no)
    X["CONTACTADO_ANTES"] = (X["pdays"] >= 0).astype(int)
    # 2) saldo con transformación logarítmica con signo (reduce la asimetría extrema)
    X["LOG_SALDO"] = np.sign(X["balance"]) * np.log1p(np.abs(X["balance"]))
    # 3) cantidad de créditos vigentes (hipotecario + personal)
    X["NUM_PRESTAMOS"] = (X["housing"] == "yes").astype(int) + (X["loan"] == "yes").astype(int)
    # 4) mes como número (captura estacionalidad ordenada)
    X["MES_NUM"] = X["month"].map({m: i + 1 for i, m in enumerate(CATEGORIAS["month"])}).fillna(0).astype(int)
    # 5) saldo negativo (sobregiro)
    X["SALDO_NEGATIVO"] = (X["balance"] < 0).astype(int)
    return X


def _columnas_numericas(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in CAT_COLS]


def construir_preprocesador(variables: list[str] | None = None, con_nuevas: bool = True,
                            escalar: bool = False) -> Pipeline:
    variables = list(variables or FEATURES_MODELO)
    cat = [c for c in CAT_COLS if c in variables]
    ct = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
         ("num", StandardScaler() if escalar else "passthrough", _columnas_numericas)],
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


def captura_top(y, proba, frac: float) -> dict:
    """Si se llama solo al `frac` de clientes con mayor probabilidad: % de suscriptores capturados y lift."""
    y = np.asarray(y); proba = np.asarray(proba)
    n = max(int(np.ceil(frac * len(y))), 1)
    idx = np.argsort(-proba, kind="stable")[:n]
    cap = y[idx].sum() / max(y.sum(), 1)
    prec = y[idx].mean()
    return {"frac": float(frac), "captura": float(cap), "precision": float(prec), "lift": float(prec / max(y.mean(), 1e-12))}


def metricas(y, proba, umbral: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= umbral).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "umbral": float(umbral), "accuracy": float(accuracy_score(y, pred)),
        "precision_0": float(p[0]), "recall_0": float(r[0]), "f1_0": float(f[0]),
        "precision_1": float(p[1]), "recall_1": float(r[1]), "f1_1": float(f[1]),
        "roc_auc": float(roc_auc_score(y, proba)), "pr_auc": float(average_precision_score(y, proba)),
        "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "top10": captura_top(y, proba, 0.10), "top20": captura_top(y, proba, 0.20),
    }


def duplicados_entre(A: pd.DataFrame, B: pd.DataFrame) -> int:
    """Número de filas de B cuyo contenido exacto (todas las columnas) también está en A."""
    ha = set(pd.util.hash_pandas_object(A.reset_index(drop=True), index=False))
    hb = pd.util.hash_pandas_object(B.reset_index(drop=True), index=False)
    return int(hb.isin(ha).sum())


def datos_tablero(X: pd.DataFrame) -> pd.DataFrame:
    """Columnas descriptivas que usa el dashboard para filtrar y segmentar."""
    return X[["age", "job", "marital", "education", "contact", "month", "poutcome", "housing", "loan",
              "balance", "previous"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Validación de registros nuevos (dashboard, req. 9.3 y 9.4)
# --------------------------------------------------------------------------- #
def validar_entrada(df_raw: pd.DataFrame, max_filas: int = 20000):
    """
    Devuelve (df_valido, errores, avisos).
    * Faltan columnas, archivo vacío o demasiado grande -> df_valido = None (error fatal).
    * Filas con valores faltantes / no numéricos / categorías no permitidas / fuera de rango se excluyen y se informan.
    """
    errores, avisos = [], []
    if df_raw is None or len(df_raw) == 0:
        return None, ["El archivo no contiene filas."], avisos
    if len(df_raw) > max_filas:
        return None, [f"El archivo tiene {len(df_raw):,} filas; el máximo permitido es {max_filas:,}."], avisos

    df = df_raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"day_of_week": "day"})
    faltan = [c for c in FEATURES_MODELO if c not in df.columns]
    if faltan:
        return None, ["Faltan columnas obligatorias: " + ", ".join(faltan) +
                      ". Descargue la plantilla CSV para ver el formato esperado."], avisos
    sobran = [c for c in df.columns if c not in FEATURES_MODELO]
    if sobran:
        avisos.append("Se ignoraron columnas que el modelo no usa: " + ", ".join(sobran[:10]) +
                      ("…" if len(sobran) > 10 else "") +
                      (". (duration y campaign no se usan a propósito: no se conocen antes de llamar.)"
                       if set(sobran) & set(EXCLUIDAS) else "."))
    df = df[FEATURES_MODELO].astype(object)

    malas = pd.Series(False, index=df.index)

    def reportar(mask: pd.Series, msg: str):
        nonlocal malas
        if mask.any():
            filas = [str(i + 1) for i in df.index[mask][:8]]
            errores.append(f"{msg} (fila{'s' if mask.sum() > 1 else ''} {', '.join(filas)}"
                           f"{'…' if mask.sum() > 8 else ''}).")
            malas |= mask

    out = pd.DataFrame(index=df.index)
    for c in FEATURES_MODELO:
        txt = df[c].astype(str).str.strip()
        vacio = df[c].isna() | (txt == "") | (txt.str.lower() == "nan")
        reportar(vacio, f"Valor faltante en «{c}»")
        if c in CATEGORIAS:
            v = txt.str.lower()
            reportar(~vacio & ~v.isin(CATEGORIAS[c]), f"«{c}» con valor no permitido (use: {', '.join(CATEGORIAS[c])})")
            out[c] = v
        else:
            num = pd.to_numeric(df[c], errors="coerce")
            reportar(~vacio & num.isna(), f"Valor no numérico en «{c}»")
            lo, hi = RANGOS[c]
            reportar(num.notna() & ((num < lo) | (num > hi)), f"«{c}» fuera del rango [{lo}, {hi}]")
            if c in ENTEROS:
                reportar(num.notna() & (num % 1 != 0), f"«{c}» debe ser un número entero")
            out[c] = num
    validos = out[~malas]
    if len(validos) == 0:
        errores.append("Ninguna fila es válida: corrija los errores indicados y vuelva a intentar.")
        return None, errores, avisos
    if malas.any():
        avisos.append(f"{int(malas.sum())} fila(s) con errores no se procesaron; se evaluaron {len(validos)}.")
    for c in NUMERICAS:
        validos[c] = validos[c].astype(float)
    return validos, errores, avisos


def avisos_extrapolacion(df: pd.DataFrame, rangos_obs: dict) -> list[str]:
    """Avisa cuando hay valores numéricos fuera del rango visto en entrenamiento."""
    out = []
    for c, (lo, hi) in rangos_obs.items():
        if c in df.columns:
            n = int(((df[c] < lo) | (df[c] > hi)).sum())
            if n:
                out.append(f"{n} valor(es) de «{c}» fuera del rango visto al entrenar [{lo:g}, {hi:g}]: "
                           "la predicción es una extrapolación poco confiable.")
    return out


def predecir(pipe, df_valido: pd.DataFrame, umbral: float) -> pd.DataFrame:
    proba = pipe.predict_proba(df_valido)[:, 1]
    out = df_valido.copy()
    out.insert(0, "PROB_SUSCRIPCION", np.round(proba, 4))
    out.insert(1, "PREDICCION", np.where(proba >= umbral, "Priorizar llamada", "No priorizar"))
    return out


# --------------------------------------------------------------------------- #
# Utilidades de guardado
# --------------------------------------------------------------------------- #
def a_python(o):
    if isinstance(o, dict):
        return {str(k): a_python(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [a_python(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return a_python(o.tolist())
    return o


def generar_requirements(ruta: Path) -> str:
    """Escribe requirements.txt con las versiones EXACTAS usadas para entrenar (el .joblib depende de ellas)."""
    from importlib import metadata

    lineas = []
    for p in ["numpy", "pandas", "scikit-learn", "joblib", "plotly", "streamlit", "matplotlib", "ucimlrepo"]:
        try:
            lineas.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lineas.append(p)
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return "\n".join(lineas)


def resumen_markdown(m: dict) -> str:
    """Resumen con las cifras clave para copiar al informe."""
    e = m["modelos"][m["elegido"]]["metricas"]
    b, a = m["modelos"]["base"]["metricas"], m["modelos"]["alt"]["metricas"]
    ok_r, ok_p = e["recall_1"] >= m["criterio"]["recall_min"], e["precision_1"] >= m["criterio"]["precision_min"]
    glob = {2: "Sí", 1: "Parcialmente", 0: "No"}[int(ok_r) + int(ok_p)]
    sn = lambda ok: "Sí" if ok else "No"
    cm = e["cm"]
    return f"""# Cifras clave para el informe (generado automáticamente)

Grupo {m['grupo']} · semilla {m['semilla']} · muestra {m['n_muestra']:,} · train {m['n_train']:,} · test {m['n_test']:,}
Clase positiva = el cliente contrata el depósito a plazo. Tasa base en prueba: {m['tasa_positivos_test']*100:.1f} %.

## 5.1 Comparación en el conjunto de prueba
| Métrica (clase 1 = suscribe) | Línea base | Alternativo |
|---|---|---|
| Umbral (elegido con CV en train) | {b['umbral']:.2f} | {a['umbral']:.2f} |
| Recall | {b['recall_1']:.3f} | {a['recall_1']:.3f} |
| Precisión | {b['precision_1']:.3f} | {a['precision_1']:.3f} |
| F1 | {b['f1_1']:.3f} | {a['f1_1']:.3f} |
| ROC-AUC | {b['roc_auc']:.3f} | {a['roc_auc']:.3f} |
| PR-AUC | {b['pr_auc']:.3f} | {a['pr_auc']:.3f} |
| Suscriptores capturados llamando al 20 % mejor puntuado | {b['top20']['captura']*100:.1f} % | {a['top20']['captura']*100:.1f} % |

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
| Recall clase suscribe | ≥ {m['criterio']['recall_min']:.2f} | {e['recall_1']:.3f} | {sn(ok_r)} |
| Precisión clase suscribe | ≥ {m['criterio']['precision_min']:.2f} | {e['precision_1']:.3f} | {sn(ok_p)} |
| Global | ambos | — | {glob} |

## Hiperparámetros elegidos (4.5)
{json.dumps(m['hiperparametros'], ensure_ascii=False, indent=2)}

## Variables más importantes (permutación, ROC-AUC en test)
""" + "\n".join(f"{i+1}. {d['variable']}: {d['importancia']:.4f}" for i, d in enumerate(m["importancias"][:8])) + "\n"
