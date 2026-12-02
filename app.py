"""
Dashboard Streamlit · Calidad de vinos «Vinho Verde» (UCI: Wine Quality, Cortez et al., 2009).

Ejecutar:  streamlit run app.py
Requiere haber ejecutado antes el cuaderno 01_proyecto_vino.ipynb (genera la carpeta artefactos/).
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import vino as vn

st.set_page_config(page_title="Calidad de vinos · Vinho Verde", page_icon="🍷", layout="wide")

# --------------------------------------------------------------------------- #
# Carga de artefactos
# --------------------------------------------------------------------------- #
@st.cache_resource
def cargar_modelo():
    return joblib.load(vn.ART_DIR / "modelo_final.joblib")


@st.cache_data
def cargar_metricas():
    return json.loads((vn.ART_DIR / "metricas.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_scores():
    return pd.read_csv(vn.ART_DIR / "test_scores.csv")


try:
    MODELO = cargar_modelo()
    M = cargar_metricas()
    SC = cargar_scores()
except Exception as e:
    st.error("No se encontraron los artefactos del modelo. Ejecute primero el cuaderno "
             "`01_proyecto_vino.ipynb` (genera la carpeta `artefactos/`).")
    st.caption(f"Detalle técnico: {e}")
    st.stop()

ELEGIDO = M["elegido"]
E = M["modelos"][ELEGIDO]["metricas"]
UMBRAL_OFICIAL = E["umbral"]
TIPOS = {0: "Tinto", 1: "Blanco"}
CRIT = M["criterio"]
CORTE_ALCOHOL = 11.0   # corte usado para el hallazgo (celda 26 del cuaderno)


def pct(x):
    return f"{x * 100:.1f} %"


# --------------------------------------------------------------------------- #
# Encabezado
# --------------------------------------------------------------------------- #
st.title("🍷 Calidad de vinos «Vinho Verde»")
st.caption("Dashboard del proyecto Solemne III · Introducción a la Ciencia de Datos · "
           f"Grupo {M['grupo']} · Técnica: clasificación · Metodología: CRISP-DM")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Contexto y hallazgo", "2 · Resultados del modelo",
                                  "3 · Explorar umbrales y segmentos", "4 · Evaluar un vino nuevo"])

# --------------------------------------------------------------------------- #
# Pestaña 1 · contexto, fuente, hallazgo
# --------------------------------------------------------------------------- #
with tab1:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Contexto")
        st.markdown(
            "- **Organización / proceso:** una bodega o cooperativa de vinos verdes que, antes de cada ciclo de cata, "
            "debe decidir qué lotes pasan primero al panel de catadores expertos (un proceso lento y costoso).\n"
            "- **Usuario:** *jefe/a de enología y control de calidad* (completar con el rol definido en el informe, req. 1.3).\n"
            "- **Decisión que informa:** priorizar qué vinos se catan primero y cuáles se evalúan para la línea premium.\n"
            f"- **Pregunta analítica:** ¿podemos clasificar, con 11 pruebas fisicoquímicas de laboratorio y el tipo de vino, "
            f"qué vinos obtendrán calidad alta (puntaje sensorial ≥ {vn.CORTE_CALIDAD})?\n"
            f"- **Criterio de éxito (fijado antes de experimentar):** recall de calidad alta ≥ {CRIT['recall_min']:.2f} "
            f"y precisión de calidad alta ≥ {CRIT['precision_min']:.2f}."
        )
        st.subheader("Fuente de los datos")
        st.markdown(
            "UCI Machine Learning Repository · *Wine Quality* · Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009) · "
            "vinos tinto y blanco «Vinho Verde» de Portugal "
            "([DOI de la ficha](https://doi.org/10.24432/C56S3T)). "
            f"Muestra de trabajo estratificada del 80 % (semilla = {M['semilla']}), sin duplicados exactos: {M['n_muestra']:,} vinos; "
            f"entrenamiento {M['n_train']:,} y prueba {M['n_test']:,}."
        )
    with c2:
        st.subheader("Hallazgo principal")
        alto = SC[SC["ALCOHOL"] >= CORTE_ALCOHOL]
        bajo = SC[SC["ALCOHOL"] < CORTE_ALCOHOL]
        if len(alto) and len(bajo):
            t_alto, t_bajo = alto["y_true"].mean(), bajo["y_true"].mean()
            st.metric(f"Calidad alta con alcohol ≥ {CORTE_ALCOHOL:.0f} % vol.", pct(t_alto),
                      delta=f"{(t_alto - t_bajo) * 100:+.1f} pp vs. alcohol menor")
            st.markdown(
                f"En el conjunto de prueba, los vinos con **alcohol de {CORTE_ALCOHOL:.0f} % o más** alcanzan calidad alta "
                f"{pct(t_alto)} de las veces frente a {pct(t_bajo)} de los de menor alcohol "
                f"({len(alto):,} vs. {len(bajo):,} vinos).\n\n"
                + ("**Implicación para la decisión:** el grado alcohólico separa bien las probabilidades de calidad alta; "
                   "puede servir para ordenar lotes al armar la cola de cata. Es asociación, no causalidad: "
                   "subir el alcohol de un vino no garantiza un mejor puntaje."
                   if t_alto > t_bajo else
                   "**Implicación:** en esta muestra el alcohol no separa bien la calidad; revisar antes de basar la decisión en él.")
            )
        else:
            st.info("No hay datos suficientes para calcular el hallazgo.")
    st.warning("**Límites:** vinos «Vinho Verde» de un solo origen, publicados en 2009; el puntaje es la mediana de catadores "
               "(subjetivo) y no hay variedad de uva, marca ni precio. El modelo apoya la priorización, no reemplaza la cata; "
               "requiere un piloto y validación con lotes recientes antes de aplicarse.")

# --------------------------------------------------------------------------- #
# Pestaña 2 · resultados del entrenamiento
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader(f"Modelo elegido: {M['modelos'][ELEGIDO]['nombre']}")
    st.caption(f"Métricas calculadas sobre el **conjunto de prueba** ({M['n_test']:,} vinos, nunca usado para ajustar) "
               f"con el umbral de decisión {UMBRAL_OFICIAL:.2f}, fijado con validación cruzada en entrenamiento.")
    k = st.columns(4)
    k[0].metric("Recall (calidad alta)", f"{E['recall_1']:.3f}", help="De los vinos que sí son de calidad alta, qué fracción detectó el modelo.")
    k[1].metric("Precisión (calidad alta)", f"{E['precision_1']:.3f}", help="De los vinos marcados como prioridad, qué fracción realmente es de calidad alta.")
    k[2].metric("F1 (calidad alta)", f"{E['f1_1']:.3f}", help="Media armónica de precisión y recall.")
    k[3].metric("ROC-AUC", f"{E['roc_auc']:.3f}", help="Capacidad de ordenar los vinos de mayor a menor probabilidad de calidad alta (0,5 = azar).")

    ok_r, ok_p = E["recall_1"] >= CRIT["recall_min"], E["precision_1"] >= CRIT["precision_min"]
    crit = pd.DataFrame({
        "Criterio (definido en 1.5)": ["Recall clase calidad alta", "Precisión clase calidad alta", "Criterio global"],
        "Umbral": [f"≥ {CRIT['recall_min']:.2f}", f"≥ {CRIT['precision_min']:.2f}", "ambos"],
        "Obtenido": [f"{E['recall_1']:.3f}", f"{E['precision_1']:.3f}", "—"],
        "¿Se cumple?": ["Sí" if ok_r else "No", "Sí" if ok_p else "No",
                        {2: "Sí", 1: "Parcialmente", 0: "No"}[int(ok_r) + int(ok_p)]],
    })
    st.dataframe(crit, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        cm = np.array(E["cm"])
        fig = px.imshow(cm, text_auto=",d", color_continuous_scale="Blues", aspect="auto",
                        x=["Predicho: calidad estándar", "Predicho: calidad alta"], y=["Real: calidad estándar", "Real: calidad alta"])
        fig.update_layout(title="Matriz de confusión (conjunto de prueba)", coloraxis_showscale=False,
                          xaxis_title="Predicción del modelo", yaxis_title="Realidad", margin=dict(t=60, b=40))
        st.plotly_chart(fig)
        st.caption(f"Se detectaron {cm[1, 1]:,} de {cm[1].sum():,} vinos de calidad alta; "
                   f"hubo {cm[0, 1]:,} falsas alarmas y {cm[1, 0]:,} vinos de calidad alta no detectados.")
    with g2:
        b, a = M["modelos"]["base"]["metricas"], M["modelos"]["alt"]["metricas"]
        nombres_m = {"recall_1": "Recall", "precision_1": "Precisión", "f1_1": "F1", "roc_auc": "ROC-AUC"}
        dfc = pd.DataFrame([{"Métrica": v, "Modelo": M["modelos"]["base"]["nombre"], "Valor": b[k_]} for k_, v in nombres_m.items()] +
                           [{"Métrica": v, "Modelo": M["modelos"]["alt"]["nombre"], "Valor": a[k_]} for k_, v in nombres_m.items()])
        fig = px.bar(dfc, x="Métrica", y="Valor", color="Modelo", barmode="group", range_y=[0, 1])
        fig.update_layout(title="Línea base vs. modelo alternativo (prueba)", yaxis_title="Valor (0–1)", margin=dict(t=60, b=40),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig)
        st.caption("Compare ambos modelos en las mismas condiciones: misma partición y misma regla para elegir el umbral.")

    imp = pd.DataFrame(M["importancias"]).head(10).iloc[::-1]
    fig = px.bar(imp, x="importancia", y="variable", orientation="h")
    fig.update_layout(title="Variables que más influyen (importancia por permutación)", xaxis_title="Caída de ROC-AUC al permutar la variable",
                      yaxis_title="", margin=dict(t=60, b=40))
    st.plotly_chart(fig)
    top3 = ", ".join(d["variable"] for d in M["importancias"][:3])
    st.info(f"**Cómo leerlo:** las variables que más influyen en el modelo son {top3}. Es asociación estadística, "
            "no causalidad. **Limitaciones:** vinos «Vinho Verde» publicados en 2009, puntaje subjetivo de catadores, "
            "sin variedad de uva, marca ni precio.")

# --------------------------------------------------------------------------- #
# Pestaña 3 · exploración (controles que actualizan los gráficos)
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Explore cómo cambian los resultados")
    st.caption("Los controles recalculan indicadores y gráficos sobre el conjunto de prueba. "
               "Es una herramienta exploratoria: el umbral oficial se fijó con validación cruzada en entrenamiento.")
    c = st.columns(4)
    mod_sel = c[0].radio("Modelo", ["alt", "base"], format_func=lambda k_: M["modelos"][k_]["nombre"])
    umbral = c[1].slider("Umbral de decisión", 0.05, 0.95, float(round(M["modelos"][mod_sel]["metricas"]["umbral"], 2)), 0.01,
                         help="Un umbral más bajo detecta más vinos de calidad alta pero genera más falsas alarmas.")
    tipo_ops = [t for t in TIPOS if t in SC["TIPO"].unique()]
    tipo_sel = c[2].multiselect("Tipo de vino", tipo_ops, default=tipo_ops, format_func=lambda k_: TIPOS[k_])
    a_min, a_max = float(np.floor(SC["ALCOHOL"].min() * 10) / 10), float(np.ceil(SC["ALCOHOL"].max() * 10) / 10)
    alc = c[3].slider("Rango de alcohol (% vol.)", a_min, a_max, (a_min, a_max), 0.1)
    seg_var = st.selectbox("Variable para segmentar la tasa de calidad alta",
                           ["Tipo de vino", "Tramo de alcohol", "Tramo de acidez volátil", "Tramo de azúcar residual", "Tramo de SO2 total"])

    f = SC[SC["TIPO"].isin(tipo_sel) & SC["ALCOHOL"].between(alc[0], alc[1])].copy()
    if len(f) == 0:
        st.warning("Los filtros dejan 0 vinos. Amplíe la selección de tipo de vino o el rango de alcohol.")
    else:
        y = f["y_true"].to_numpy()
        proba = f["proba_" + mod_sel].to_numpy()
        pred = (proba >= umbral).astype(int)
        tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
        fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
        rec = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec + rec) else float("nan")
        fmt = lambda v: "s/d" if np.isnan(v) else f"{v:.3f}"
        k = st.columns(5)
        k[0].metric("Vinos", f"{len(f):,}")
        k[1].metric("Calidad alta real", pct(y.mean()))
        k[2].metric("Recall", fmt(rec))
        k[3].metric("Precisión", fmt(prec))
        k[4].metric("F1", fmt(f1))
        if tp + fn == 0:
            st.warning("En este segmento no hay vinos de calidad alta: el recall no se puede calcular (s/d).")
        if tp + fp == 0:
            st.warning("Con este umbral no se prioriza ningún vino: la precisión no se puede calcular (s/d).")

        g1, g2 = st.columns(2)
        with g1:
            ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
            rs, ps = [], []
            for t in ts:
                pr = proba >= t
                a_ = int((pr & (y == 1)).sum())
                rs.append(a_ / max(int((y == 1).sum()), 1)); ps.append(a_ / max(int(pr.sum()), 1) if pr.sum() else np.nan)
            fig = go.Figure()
            fig.add_scatter(x=ts, y=rs, name="Recall", mode="lines")
            fig.add_scatter(x=ts, y=ps, name="Precisión", mode="lines")
            fig.add_vline(x=umbral, line_dash="dash", annotation_text=f"umbral {umbral:.2f}")
            fig.add_hline(y=CRIT["recall_min"], line_dash="dot", line_color="gray", annotation_text="meta recall")
            fig.update_layout(title="Recall y precisión según el umbral", xaxis_title="Umbral de decisión",
                              yaxis_title="Valor (0–1)", yaxis_range=[0, 1], margin=dict(t=60, b=40), legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig)
            st.caption("Al subir el umbral baja el recall y (en general) sube la precisión: es el balance entre detectar más vinos buenos y priorizar menos falsos.")
        with g2:
            cm = np.array([[tn, fp], [fn, tp]])
            fig = px.imshow(cm, text_auto=",d", color_continuous_scale="Blues", aspect="auto",
                            x=["Predicho: calidad estándar", "Predicho: calidad alta"], y=["Real: calidad estándar", "Real: calidad alta"])
            fig.update_layout(title="Matriz de confusión con los filtros actuales", coloraxis_showscale=False,
                              xaxis_title="Predicción", yaxis_title="Realidad", margin=dict(t=60, b=40))
            st.plotly_chart(fig)

        if seg_var == "Tipo de vino":
            f["segmento"] = f["TIPO"].map(TIPOS)
            orden = list(TIPOS.values())
        elif seg_var == "Tramo de alcohol":
            orden = ["≤ 9,5", "9,5–10,5", "10,5–11,5", "> 11,5"]
            f["segmento"] = pd.cut(f["ALCOHOL"], [0, 9.5, 10.5, 11.5, 100], labels=orden).astype(str)
        elif seg_var == "Tramo de acidez volátil":
            orden = ["≤ 0,2", "0,2–0,3", "0,3–0,4", "0,4–0,6", "> 0,6"]
            f["segmento"] = pd.cut(f["VOLATILE_ACIDITY"], [-1, 0.2, 0.3, 0.4, 0.6, 100], labels=orden).astype(str)
        elif seg_var == "Tramo de azúcar residual":
            orden = ["≤ 2", "2–5", "5–10", "> 10"]
            f["segmento"] = pd.cut(f["RESIDUAL_SUGAR"], [-1, 2, 5, 10, 1000], labels=orden).astype(str)
        else:
            orden = ["≤ 75", "75–125", "125–175", "> 175"]
            f["segmento"] = pd.cut(f["TOTAL_SO2"], [-1, 75, 125, 175, 10000], labels=orden).astype(str)
        seg = f.groupby("segmento")["y_true"].agg(tasa="mean", n="size")
        seg = seg.reindex([o for o in orden if o in seg.index]).reset_index()
        seg["tasa"] = seg["tasa"] * 100
        fig = px.bar(seg, x="segmento", y="tasa", hover_data={"n": True, "tasa": ":.1f"}, text=seg["tasa"].round(1).astype(str) + " %")
        fig.update_layout(title=f"Tasa de calidad alta real por: {seg_var.lower()}", xaxis_title=seg_var, yaxis_title="% de calidad alta",
                          margin=dict(t=60, b=40))
        st.plotly_chart(fig)
        mejor = seg.loc[seg["tasa"].idxmax()]
        st.info(f"**Implicación:** en esta selección, el segmento «{mejor['segmento']}» tiene la mayor tasa de calidad alta "
                f"({mejor['tasa']:.1f} %, n = {int(mejor['n']):,}); es un candidato para pasar primero a cata. "
                "Segmentos con pocos vinos (ver n al pasar el cursor) deben interpretarse con cautela.")

# --------------------------------------------------------------------------- #
# Pestaña 4 · nuevo registro (formulario o CSV)
# --------------------------------------------------------------------------- #
CAMPOS = {  # columna: (etiqueta, valor inicial, paso, formato)
    "FIXED_ACIDITY": ("Acidez fija (g/dm³)", 7.4, 0.1, "%.2f"),
    "VOLATILE_ACIDITY": ("Acidez volátil (g/dm³)", 0.70, 0.01, "%.3f"),
    "CITRIC_ACID": ("Ácido cítrico (g/dm³)", 0.0, 0.01, "%.2f"),
    "RESIDUAL_SUGAR": ("Azúcar residual (g/dm³)", 1.9, 0.1, "%.1f"),
    "CHLORIDES": ("Cloruros (g/dm³)", 0.076, 0.001, "%.3f"),
    "FREE_SO2": ("SO2 libre (mg/dm³)", 11.0, 1.0, "%.0f"),
    "TOTAL_SO2": ("SO2 total (mg/dm³)", 34.0, 1.0, "%.0f"),
    "DENSITY": ("Densidad (g/cm³)", 0.9978, 0.0001, "%.4f"),
    "PH": ("pH", 3.51, 0.01, "%.2f"),
    "SULPHATES": ("Sulfatos (g/dm³)", 0.56, 0.01, "%.2f"),
    "ALCOHOL": ("Alcohol (% vol.)", 9.4, 0.1, "%.1f"),
}

with tab4:
    st.subheader("Evaluar un vino nuevo")
    st.caption(f"El modelo ({M['modelos'][ELEGIDO]['nombre']}) devuelve la probabilidad de calidad alta y marca el vino como prioridad "
               f"si supera el umbral oficial ({UMBRAL_OFICIAL:.2f}). La probabilidad es una estimación, no reemplaza la cata.")
    modo = st.radio("Forma de ingreso", ["Formulario (un vino)", "Archivo CSV (varios vinos)"], horizontal=True)

    if modo.startswith("Formulario"):
        with st.form("form_vino"):
            tipo_ = st.selectbox("Tipo de vino", list(TIPOS), format_func=lambda k_: TIPOS[k_])
            st.markdown("**Pruebas fisicoquímicas de laboratorio**")
            campos = [c_ for c_ in vn.FEATURES_MODELO if c_ != "TIPO"]
            vals = {}
            cols = st.columns(4)
            for i, c_ in enumerate(campos):
                etq, ini, paso, fm = CAMPOS[c_]
                vals[c_] = cols[i % 4].number_input(etq, value=float(ini), step=float(paso), format=fm, key=f"campo_{c_}")
            enviar = st.form_submit_button("Evaluar vino", type="primary")
        if enviar:
            fila = {"TIPO": tipo_, **vals}
            ok, errs, avisos = vn.validar_entrada(pd.DataFrame([fila]))
            if ok is None:
                st.error("No se pudo evaluar el registro:\n\n" + "\n\n".join(f"• {e}" for e in errs))
            else:
                try:
                    res = vn.predecir(MODELO, ok, UMBRAL_OFICIAL)
                    p = float(res["PROB_CALIDAD_ALTA"].iloc[0])
                    alerta = p >= UMBRAL_OFICIAL
                    (st.success if alerta else st.info)(f"**{res['PREDICCION'].iloc[0]}** · probabilidad estimada de calidad alta: {p * 100:.1f} %")
                    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " %"},
                                                 title={"text": "Probabilidad de calidad alta"},
                                                 gauge={"axis": {"range": [0, 100]},
                                                        "threshold": {"line": {"width": 4}, "value": UMBRAL_OFICIAL * 100},
                                                        "bar": {"color": "#55A868" if alerta else "#4C72B0"}}))
                    fig.update_layout(height=260, margin=dict(t=60, b=10))
                    st.plotly_chart(fig)
                    st.caption("La línea marca el umbral de prioridad. La probabilidad es una estimación del modelo, no una certeza.")
                except Exception as e:  # nunca dejar caer la app
                    st.error("Ocurrió un error al calcular la predicción. Revise los valores ingresados.")
                    st.caption(f"Detalle técnico: {e}")
    else:
        plantilla = pd.DataFrame([{"TIPO": 0, **{c_: CAMPOS[c_][1] for c_ in vn.FEATURES_MODELO if c_ != "TIPO"}}])
        st.download_button("⬇ Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"),
                           file_name="plantilla_vinos.csv", mime="text/csv")
        st.caption("Columnas obligatorias: " + ", ".join(vn.FEATURES_MODELO) + ". TIPO: 0 = tinto, 1 = blanco. "
                   "Se aceptan columnas extra (se ignoran) y los nombres originales de UCI (p. ej. «fixed acidity»).")
        archivo = st.file_uploader("Suba un archivo CSV", type=["csv"])
        if archivo is not None:
            try:
                crudo = pd.read_csv(archivo)
                if crudo.shape[1] == 1:       # probablemente separado por «;» (formato de UCI)
                    archivo.seek(0)
                    crudo = pd.read_csv(archivo, sep=";")
            except Exception:
                try:
                    archivo.seek(0)
                    crudo = pd.read_csv(archivo, sep=";")
                except Exception:
                    crudo = None
                    st.error("No se pudo leer el archivo como CSV. Verifique que tenga encabezados y use coma o punto y coma como separador.")
            if crudo is not None:
                ok, errs, avisos = vn.validar_entrada(crudo)
                for av in avisos:
                    st.warning(av)
                if errs:
                    (st.error if ok is None else st.warning)("Problemas detectados:\n\n" + "\n\n".join(f"• {e}" for e in errs))
                if ok is not None:
                    try:
                        res = vn.predecir(MODELO, ok, UMBRAL_OFICIAL)
                        n_prio = int((res["PREDICCION"].str.startswith("PRIORIZAR")).sum())
                        st.success(f"Se evaluaron {len(res):,} vinos; {n_prio:,} marcados como prioridad (posible calidad alta).")
                        st.dataframe(res.sort_values("PROB_CALIDAD_ALTA", ascending=False))
                        st.download_button("⬇ Descargar resultados", res.to_csv(index=False).encode("utf-8"),
                                           file_name="resultados_vinos.csv", mime="text/csv")
                    except Exception as e:
                        st.error("Ocurrió un error al calcular las predicciones. Revise los valores del archivo.")
                        st.caption(f"Detalle técnico: {e}")

st.divider()
st.caption("Proyecto académico con datos de UCI Wine Quality (Cortez et al., 2009). No reemplaza la cata de un panel experto.")
