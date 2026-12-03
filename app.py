"""
Dashboard Streamlit · Priorización de llamadas de marketing bancario (UCI: Bank Marketing).

Ejecutar:  streamlit run app.py
Requiere haber ejecutado antes el cuaderno 01_proyecto_banco.ipynb (genera la carpeta artefactos/).
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import banco as bm

st.set_page_config(page_title="Priorización de llamadas · Bank Marketing", page_icon="📞", layout="wide")


# --------------------------------------------------------------------------- #
# Carga de artefactos
# --------------------------------------------------------------------------- #
@st.cache_resource
def cargar_modelo():
    return joblib.load(bm.ART_DIR / "modelo_final.joblib")


@st.cache_data
def cargar_metricas():
    return json.loads((bm.ART_DIR / "metricas.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_scores():
    return pd.read_csv(bm.ART_DIR / "test_scores.csv", keep_default_na=False)


try:
    MODELO = cargar_modelo()
    M = cargar_metricas()
    SC = cargar_scores()
except Exception as e:
    st.error("No se encontraron los artefactos del modelo. Ejecute primero el cuaderno "
             "`01_proyecto_banco.ipynb` (genera la carpeta `artefactos/`).")
    st.caption(f"Detalle técnico: {e}")
    st.stop()

ELEGIDO = M["elegido"]
E = M["modelos"][ELEGIDO]["metricas"]
UMBRAL_OFICIAL = E["umbral"]
CRIT = M["criterio"]
TASA_BASE = M["tasa_positivos_test"]


def pct(x):
    return f"{x * 100:.1f} %"


def es(col, val):
    return bm.ES.get(col, {}).get(val, val)


def curva_ganancia(y, proba, max_pts=250):
    """% de suscriptores capturados al llamar a los mejor puntuados."""
    orden = np.argsort(-proba, kind="stable")
    cum = np.cumsum(y[orden]) / max(y.sum(), 1)
    x = np.arange(1, len(y) + 1) / len(y)
    paso = max(len(x) // max_pts, 1)
    return x[::paso] * 100, cum[::paso] * 100


# --------------------------------------------------------------------------- #
# Encabezado
# --------------------------------------------------------------------------- #
st.title("📞 Priorización de llamadas de marketing bancario")
st.caption("Dashboard del proyecto Solemne III · Introducción a la Ciencia de Datos · "
           f"Grupo {M['grupo']} · Técnica: clasificación · Metodología: CRISP-DM")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Contexto y hallazgo", "2 · Resultados del modelo",
                                  "3 · Explorar umbrales y segmentos", "4 · Evaluar un cliente nuevo"])

# --------------------------------------------------------------------------- #
# Pestaña 1 · contexto, fuente, hallazgo
# --------------------------------------------------------------------------- #
with tab1:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Contexto")
        st.markdown(
            "- **Organización / proceso:** un banco portugués que vende un *depósito a plazo* mediante campañas de llamadas telefónicas; "
            "cada llamada consume tiempo del call center.\n"
            "- **Usuario:** *jefe/a de campañas de marketing directo* (completar con el rol definido en el informe, req. 1.3).\n"
            "- **Decisión que informa:** a quiénes llamar primero (y cuántos clientes de la lista llamar) para lograr más suscripciones por llamada.\n"
            "- **Pregunta analítica:** ¿podemos clasificar, con información disponible *antes* de llamar, quién contratará el depósito?\n"
            f"- **Criterio de éxito (fijado antes de experimentar):** recall de la clase «contrata» ≥ {CRIT['recall_min']:.2f} "
            f"y precisión ≥ {CRIT['precision_min']:.2f} (≈ 2 veces la tasa base de llamar al azar).\n"
            "- **Variables excluidas a propósito:** `duration` y `campaign`; no se conocen antes de llamar (fuga de información)."
        )
        st.subheader("Fuente de los datos")
        st.markdown(
            f"{bm.CITA}  \nCampañas de mayo 2008 a noviembre 2010. "
            f"Muestra de trabajo estratificada del 80 % (semilla = {M['semilla']}): {M['n_muestra']:,} contactos; "
            f"entrenamiento {M['n_train']:,} y prueba {M['n_test']:,}."
        )
    with c2:
        st.subheader("Hallazgo principal")
        y_ = SC["y_true"].to_numpy(); p_ = SC["proba_" + ELEGIDO].to_numpy()
        t20 = bm.captura_top(y_, p_, 0.20)
        st.metric("Suscriptores capturados llamando al 20 % mejor puntuado", pct(t20["captura"]),
                  delta=f"{(t20['captura'] - 0.20) * 100:+.1f} pp vs. llamar al azar")
        st.markdown(
            f"En el conjunto de prueba, si el call center llama solo al **20 %** de los clientes con mayor probabilidad, "
            f"contacta al **{pct(t20['captura'])}** de quienes contratarían, con una tasa de éxito de {pct(t20['precision'])} "
            f"frente a {pct(TASA_BASE)} de llamar sin priorizar (lift {t20['lift']:.1f}×).\n\n"
            + ("**Implicación para la decisión:** se pueden reducir las llamadas de forma importante perdiendo pocas ventas; "
               "conviene validarlo con un piloto antes de aplicarlo."
               if t20["captura"] > 0.20 else
               "**Implicación:** en esta muestra el modelo no supera al azar; no debería usarse para priorizar.")
        )
    st.warning("**Límites:** datos de 2008–2010 de un solo banco. El modelo ordena una lista de llamadas; no reemplaza el juicio del equipo "
               "comercial y requiere validación con datos recientes y un piloto. Los datos están ordenados por fecha y se evaluó con partición aleatoria.")

# --------------------------------------------------------------------------- #
# Pestaña 2 · resultados del entrenamiento
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader(f"Modelo elegido: {M['modelos'][ELEGIDO]['nombre']}")
    st.caption(f"Métricas calculadas sobre el **conjunto de prueba** ({M['n_test']:,} clientes, nunca usado para ajustar) "
               f"con el umbral de decisión {UMBRAL_OFICIAL:.2f}, fijado con validación cruzada en entrenamiento.")
    k = st.columns(4)
    k[0].metric("Recall (contrata)", f"{E['recall_1']:.3f}", help="De los clientes que sí contrataron, qué fracción detectó el modelo.")
    k[1].metric("Precisión (contrata)", f"{E['precision_1']:.3f}", help="De los clientes marcados para llamar, qué fracción contrató.")
    k[2].metric("F1 (contrata)", f"{E['f1_1']:.3f}", help="Media armónica de precisión y recall.")
    k[3].metric("ROC-AUC", f"{E['roc_auc']:.3f}", help="Capacidad de ordenar clientes de mayor a menor probabilidad (0,5 = azar).")

    ok_r, ok_p = E["recall_1"] >= CRIT["recall_min"], E["precision_1"] >= CRIT["precision_min"]
    crit = pd.DataFrame({
        "Criterio (definido en 1.5)": ["Recall clase contrata", "Precisión clase contrata", "Criterio global"],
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
                        x=["Predicho: no contrata", "Predicho: contrata"], y=["Real: no contrata", "Real: contrata"])
        fig.update_layout(title="Matriz de confusión (conjunto de prueba)", coloraxis_showscale=False,
                          xaxis_title="Predicción del modelo", yaxis_title="Realidad", margin=dict(t=60, b=40))
        st.plotly_chart(fig)
        st.caption(f"Se detectaron {cm[1, 1]:,} de {cm[1].sum():,} suscripciones reales; "
                   f"hubo {cm[0, 1]:,} llamadas a clientes que no contrataron y {cm[1, 0]:,} suscripciones no detectadas.")
    with g2:
        b, a = M["modelos"]["base"]["metricas"], M["modelos"]["alt"]["metricas"]
        nombres_m = {"recall_1": "Recall", "precision_1": "Precisión", "f1_1": "F1", "roc_auc": "ROC-AUC"}
        dfc = pd.DataFrame([{"Métrica": v, "Modelo": M["modelos"]["base"]["nombre"], "Valor": b[k_]} for k_, v in nombres_m.items()] +
                           [{"Métrica": v, "Modelo": M["modelos"]["alt"]["nombre"], "Valor": a[k_]} for k_, v in nombres_m.items()])
        fig = px.bar(dfc, x="Métrica", y="Valor", color="Modelo", barmode="group", range_y=[0, 1])
        fig.update_layout(title="Línea base vs. modelo alternativo (prueba)", yaxis_title="Valor (0–1)", margin=dict(t=60, b=40),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig)
        st.caption("Ambos modelos se comparan en las mismas condiciones: misma partición y misma regla para elegir el umbral.")

    imp = pd.DataFrame(M["importancias"]).head(10).iloc[::-1]
    fig = px.bar(imp, x="importancia", y="variable", orientation="h")
    fig.update_layout(title="Variables que más influyen (importancia por permutación)", xaxis_title="Caída de ROC-AUC al permutar la variable",
                      yaxis_title="", margin=dict(t=60, b=40))
    st.plotly_chart(fig)
    top3 = ", ".join(d["variable"] for d in M["importancias"][:3])
    tiempo = {"contact", "month", "day"} & {d["variable"] for d in M["importancias"][:3]}
    if tiempo:
        st.warning("**Ojo:** entre las variables más influyentes hay " + ", ".join(sorted(tiempo)) + ", que describen *cuándo y cómo* se contactó, "
                   "no el perfil del cliente. Reflejan el proceso de las campañas de 2008–2010 y pueden no repetirse hoy.")
    st.info(f"**Cómo leerlo:** las variables que más influyen en el modelo son {top3}. Es asociación estadística, no causalidad. "
            "**Limitaciones:** datos de 2008–2010, un solo banco, sin variables macroeconómicas; no se usan `duration` ni `campaign` "
            "porque no se conocen antes de llamar, por lo que el desempeño es más modesto que el de modelos que sí las usan.")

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
                         help="Un umbral más bajo marca más clientes para llamar (más recall, menos precisión).")
    contactos = sorted(SC["contact"].unique())
    cont_sel = c[2].multiselect("Medio de contacto", contactos, default=contactos, format_func=lambda v: es("contact", v))
    a_min, a_max = int(SC["age"].min()), int(SC["age"].max())
    edad = c[3].slider("Rango de edad", a_min, a_max, (a_min, a_max))
    SEGS = {"Empleo": "job", "Mes del último contacto": "month", "Resultado de la campaña anterior": "poutcome",
            "Medio de contacto": "contact", "Nivel educativo": "education", "Crédito hipotecario": "housing",
            "Tramo de edad": "edad_tramo"}
    seg_label = st.selectbox("Variable para segmentar la tasa de suscripción", list(SEGS))

    f = SC[SC["contact"].isin(cont_sel) & SC["age"].between(edad[0], edad[1])].copy()
    if len(f) == 0:
        st.warning("Los filtros dejan 0 clientes. Amplíe el medio de contacto o el rango de edad.")
    else:
        y = f["y_true"].to_numpy()
        proba = f["proba_" + mod_sel].to_numpy()
        pred = (proba >= umbral).astype(int)
        tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
        fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
        rec = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec + rec) else float("nan")
        llamados = (tp + fp) / len(f)
        fmt = lambda v: "s/d" if np.isnan(v) else f"{v:.3f}"
        k = st.columns(6)
        k[0].metric("Clientes", f"{len(f):,}")
        k[1].metric("Tasa real de suscripción", pct(y.mean()))
        k[2].metric("% de la lista a llamar", pct(llamados))
        k[3].metric("Recall", fmt(rec))
        k[4].metric("Precisión", fmt(prec))
        k[5].metric("Lift vs. azar", "s/d" if np.isnan(prec) or y.mean() == 0 else f"{prec / y.mean():.2f}×")
        if tp + fn == 0:
            st.warning("En esta selección no hay suscripciones reales: el recall no se puede calcular (s/d).")
        if tp + fp == 0:
            st.warning("Con este umbral no se marca ningún cliente para llamar: la precisión no se puede calcular (s/d).")

        g1, g2 = st.columns(2)
        with g1:
            ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
            rs, ps = [], []
            for t in ts:
                pr = proba >= t
                a_ = int((pr & (y == 1)).sum())
                rs.append(a_ / max(int((y == 1).sum()), 1)); ps.append(a_ / int(pr.sum()) if pr.sum() else np.nan)
            fig = go.Figure()
            fig.add_scatter(x=ts, y=rs, name="Recall", mode="lines")
            fig.add_scatter(x=ts, y=ps, name="Precisión", mode="lines")
            fig.add_vline(x=umbral, line_dash="dash", annotation_text=f"umbral {umbral:.2f}")
            fig.add_hline(y=CRIT["recall_min"], line_dash="dot", line_color="gray", annotation_text="meta recall")
            fig.update_layout(title="Recall y precisión según el umbral", xaxis_title="Umbral de decisión",
                              yaxis_title="Valor (0–1)", yaxis_range=[0, 1], margin=dict(t=60, b=40), legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig)
            st.caption("Al subir el umbral se llama a menos clientes: baja el recall y (en general) sube la precisión.")
        with g2:
            gx, gy = curva_ganancia(y, proba)
            fig = go.Figure()
            fig.add_scatter(x=gx, y=gy, name="Modelo", mode="lines")
            fig.add_scatter(x=[0, 100], y=[0, 100], name="Llamar al azar", mode="lines", line=dict(dash="dash"))
            if tp + fp > 0 and (tp + fn) > 0:
                fig.add_scatter(x=[llamados * 100], y=[rec * 100], name="Umbral actual", mode="markers", marker=dict(size=12))
            fig.update_layout(title="Curva de ganancia: ¿cuántas suscripciones se capturan?",
                              xaxis_title="% de clientes llamados (de mayor a menor probabilidad)",
                              yaxis_title="% de suscriptores capturados", margin=dict(t=60, b=40), legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig)
            st.caption("Cuanto más se separa la curva de la diagonal, más útil es priorizar la lista con el modelo.")

        col = SEGS[seg_label]
        if col == "edad_tramo":
            f["segmento"] = pd.cut(f["age"], [0, 29, 39, 49, 59, 200], labels=["<30", "30–39", "40–49", "50–59", "60+"]).astype(str)
        else:
            f["segmento"] = f[col].map(lambda v: es(col, v))
        seg = f.groupby("segmento")["y_true"].agg(tasa="mean", n="size").reset_index()
        seg["tasa"] = seg["tasa"] * 100
        if col == "month":
            orden = [bm.ES["month"][m] for m in bm.CATEGORIAS["month"]]
            seg["_o"] = seg["segmento"].map({m: i for i, m in enumerate(orden)}); seg = seg.sort_values("_o")
        fig = px.bar(seg, x="segmento", y="tasa", hover_data={"n": True, "tasa": ":.1f"}, text=seg["tasa"].round(1).astype(str) + " %")
        fig.add_hline(y=y.mean() * 100, line_dash="dot", annotation_text="tasa de la selección")
        fig.update_layout(title=f"Tasa real de suscripción por: {seg_label.lower()}", xaxis_title=seg_label,
                          yaxis_title="% que contrata", margin=dict(t=60, b=40))
        st.plotly_chart(fig)
        seg_ok = seg[seg["n"] >= 30]
        if len(seg_ok):
            mejor = seg_ok.loc[seg_ok["tasa"].idxmax()]
            st.info(f"**Implicación:** en esta selección, el segmento «{mejor['segmento']}» tiene la mayor tasa de suscripción "
                    f"({mejor['tasa']:.1f} %, n = {int(mejor['n']):,}); es candidato a prioridad en la lista de llamadas. "
                    "Solo se comparan segmentos con al menos 30 clientes (ver n al pasar el cursor).")

# --------------------------------------------------------------------------- #
# Pestaña 4 · nuevo registro (formulario o CSV)
# --------------------------------------------------------------------------- #
def mostrar_resultado(res_df, extra_avisos=()):
    for av in extra_avisos:
        st.warning(av)
    st.dataframe(res_df.sort_values("PROB_SUSCRIPCION", ascending=False))


with tab4:
    st.subheader("Evaluar un cliente nuevo")
    st.caption(f"El modelo ({M['modelos'][ELEGIDO]['nombre']}) devuelve la probabilidad de que el cliente contrate y marca «Priorizar llamada» "
               f"si supera el umbral oficial ({UMBRAL_OFICIAL:.2f}). Solo usa información disponible antes de llamar.")
    modo = st.radio("Forma de ingreso", ["Formulario (un cliente)", "Archivo CSV (varios clientes)"], horizontal=True)

    if modo.startswith("Formulario"):
        with st.form("form_cliente"):
            a, b_, c_, d_ = st.columns(4)
            age = a.number_input("Edad", value=40.0, step=1.0, format="%.0f")
            job = b_.selectbox("Empleo", bm.CATEGORIAS["job"], index=4, format_func=lambda v: es("job", v))
            marital = c_.selectbox("Estado civil", bm.CATEGORIAS["marital"], index=1, format_func=lambda v: es("marital", v))
            education = d_.selectbox("Educación", bm.CATEGORIAS["education"], index=1, format_func=lambda v: es("education", v))
            a, b_, c_, d_ = st.columns(4)
            default = a.selectbox("Crédito en mora", bm.CATEGORIAS["default"], format_func=lambda v: es("default", v))
            housing = b_.selectbox("Crédito hipotecario", bm.CATEGORIAS["housing"], index=1, format_func=lambda v: es("housing", v))
            loan = c_.selectbox("Crédito personal", bm.CATEGORIAS["loan"], format_func=lambda v: es("loan", v))
            balance = d_.number_input("Saldo anual promedio (€)", value=1000.0, step=100.0, format="%.0f")
            a, b_, c_, d_ = st.columns(4)
            contact = a.selectbox("Medio de contacto", bm.CATEGORIAS["contact"], format_func=lambda v: es("contact", v))
            month = b_.selectbox("Mes del contacto", bm.CATEGORIAS["month"], index=4, format_func=lambda v: es("month", v))
            day = c_.number_input("Día del mes", value=15.0, step=1.0, format="%.0f")
            poutcome = d_.selectbox("Resultado campaña anterior", bm.CATEGORIAS["poutcome"], index=3, format_func=lambda v: es("poutcome", v))
            a, b_, _, _ = st.columns(4)
            pdays = a.number_input("Días desde el último contacto previo (−1 = nunca)", value=-1.0, step=1.0, format="%.0f")
            previous = b_.number_input("Contactos previos", value=0.0, step=1.0, format="%.0f")
            enviar = st.form_submit_button("Evaluar cliente", type="primary")
        if enviar:
            fila = {"age": age, "job": job, "marital": marital, "education": education, "default": default, "balance": balance,
                    "housing": housing, "loan": loan, "contact": contact, "day": day, "month": month, "pdays": pdays,
                    "previous": previous, "poutcome": poutcome}
            ok, errs, avisos = bm.validar_entrada(pd.DataFrame([fila]))
            if ok is None:
                st.error("No se pudo evaluar el registro:\n\n" + "\n\n".join(f"• {e}" for e in errs))
            else:
                try:
                    for av in bm.avisos_extrapolacion(ok, M.get("rangos_train", {})):
                        st.warning(av)
                    res = bm.predecir(MODELO, ok, UMBRAL_OFICIAL)
                    p = float(res["PROB_SUSCRIPCION"].iloc[0])
                    alerta = p >= UMBRAL_OFICIAL
                    (st.success if alerta else st.info)(
                        f"**{res['PREDICCION'].iloc[0]}** · probabilidad estimada de contratar: {p * 100:.1f} % "
                        f"(tasa base: {TASA_BASE * 100:.1f} %)")
                    fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " %"},
                                                 title={"text": "Probabilidad de contratar"},
                                                 gauge={"axis": {"range": [0, 100]},
                                                        "threshold": {"line": {"width": 4}, "value": UMBRAL_OFICIAL * 100},
                                                        "bar": {"color": "#55A868" if alerta else "#4C72B0"}}))
                    fig.update_layout(height=260, margin=dict(t=60, b=10))
                    st.plotly_chart(fig)
                    st.caption("La línea marca el umbral para priorizar. La probabilidad es una estimación del modelo, no una certeza; "
                               "el modelo se entrenó con probabilidades de clase balanceadas, por lo que no es una probabilidad calibrada.")
                except Exception as e:  # nunca dejar caer la app
                    st.error("Ocurrió un error al calcular la predicción. Revise los valores ingresados.")
                    st.caption(f"Detalle técnico: {e}")
    else:
        plantilla = pd.DataFrame([{"age": 40, "job": "management", "marital": "married", "education": "secondary", "default": "no",
                                   "balance": 1000, "housing": "yes", "loan": "no", "contact": "cellular", "day": 15, "month": "may",
                                   "pdays": -1, "previous": 0, "poutcome": "unknown"}])
        st.download_button("⬇ Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"),
                           file_name="plantilla_clientes.csv", mime="text/csv")
        st.caption("Columnas obligatorias: " + ", ".join(bm.FEATURES_MODELO) + ". Las categorías van en inglés como en UCI "
                   "(p. ej. job = management, month = may). Se ignoran columnas extra (como duration y campaign).")
        archivo = st.file_uploader("Suba un archivo CSV", type=["csv"])
        if archivo is not None:
            crudo = None
            try:
                crudo = pd.read_csv(archivo, keep_default_na=False)
                if crudo.shape[1] == 1:  # probablemente separado por «;»
                    archivo.seek(0)
                    crudo = pd.read_csv(archivo, sep=";", keep_default_na=False)
            except Exception:
                st.error("No se pudo leer el archivo como CSV. Verifique que tenga encabezados y use coma o punto y coma como separador.")
            if crudo is not None:
                ok, errs, avisos = bm.validar_entrada(crudo)
                for av in avisos:
                    st.warning(av)
                if errs:
                    (st.error if ok is None else st.warning)("Problemas detectados:\n\n" + "\n\n".join(f"• {e}" for e in errs))
                if ok is not None:
                    try:
                        res = bm.predecir(MODELO, ok, UMBRAL_OFICIAL)
                        n_alert = int((res["PREDICCION"] == "Priorizar llamada").sum())
                        st.success(f"Se evaluaron {len(res):,} clientes; {n_alert:,} marcados para priorizar la llamada.")
                        mostrar_resultado(res, bm.avisos_extrapolacion(ok, M.get("rangos_train", {})))
                        st.download_button("⬇ Descargar resultados", res.to_csv(index=False).encode("utf-8"),
                                           file_name="resultados_priorizacion.csv", mime="text/csv")
                    except Exception as e:
                        st.error("Ocurrió un error al calcular las predicciones. Revise los valores del archivo.")
                        st.caption(f"Detalle técnico: {e}")

st.divider()
st.caption(f"Proyecto académico. Datos: {bm.CITA}")
