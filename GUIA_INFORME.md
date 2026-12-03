# Guía para redactar el informe a partir del código

Caso: **Bank Marketing (UCI)** · técnica: **clasificación** · app: **Streamlit + Plotly**.
Cita de los datos: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
Cada celda del cuaderno empieza con `# Celda N`: cítela como «Cuaderno 1, celda N».

## 0. Antes de entregar (lo que le toca al grupo)
| Pendiente | Detalle |
|---|---|
| **Número de grupo** | En `banco.py`, `GRUPO = 1` → cámbielo. Es la semilla de todo. **Sus cifras cambiarán un poco** respecto de las de referencia de esta guía (obtenidas con semilla 1). |
| **Ejecutar el cuaderno** | *Restart & Run All*. El cuaderno entregado no trae salidas. Genera `artefactos/` y `requirements.txt` con versiones exactas. |
| **Criterio de éxito** | `RECALL_OBJ = 0.60` y `PRECISION_MIN = 0.25` son una propuesta (la precisión equivale a ≈ 2× la tasa base de 11,7 %). Acuérdenlo y justifíquenlo; **no lo cambien después de ver resultados** sin registrarlo en la celda 18 (req. 3.6). |
| **Publicar la app** | GitHub + Streamlit Community Cloud (pasos en `README.md`). Probar la URL en incógnito. |
| **Revisión con IA (req. 8)** | La hace el grupo con sus resultados (ver §8). |
| **Texto del informe** | Preguntas CRISP-DM (1.1, 2.1, 3.1, 4.1), rol del usuario (1.3), pregunta (1.4) y redacción de limitaciones. |

## 1. Archivos
- `banco.py`: lógica compartida (cuaderno y dashboard dan lo mismo).
- `01_proyecto_banco.ipynb`: fases 1–7 y guardado de artefactos.
- `app.py`: dashboard (req. 9).
- `artefactos/` (lo genera el cuaderno): `modelo_final.joblib`, `metricas.json`, `test_scores.csv`, `resumen_para_informe.md` (**tablas con las cifras clave ya calculadas**).
- `data/`: `bank-full.csv` (45.211 registros, el mismo conjunto que entrega `fetch_ucirepo(id=222)`) y `bank-names.txt` (documentación). Del zip entregado no se usan `bank.csv` (10 % del anterior) ni `bank-additional` (otro archivo, con variables macroeconómicas).

## 2. Planteamiento
Un banco portugués vende un **depósito a plazo** por llamadas. El modelo ordena la lista de clientes **antes de llamar** para priorizar a quienes más probablemente contraten. Clase positiva: el cliente contrata (11,7 %).
**Decisión clave de diseño:** `duration` (duración de la llamada) y `campaign` **se excluyen** porque no se conocen antes de llamar. La documentación de UCI recomienda descartar `duration`. Esto es lo central de los requisitos 3.5 y 4.6.

## 3. Requisitos 1–2: problema y datos
| Req. | Qué hace el código | Celda | Qué escribir |
|---|---|---|---|
| 1.5 | Registra el criterio de éxito en código | 2 | Métrica, umbral y justificación (costo de perder una venta vs. eficiencia del call center). |
| — | Importación con `ucimlrepo` (`fetch_ucirepo(id=222)`), metadata y variables | 3 | Mencione que se verificó la fuente; si no hay internet, el proyecto usa la copia local. |
| 2.2 | Ficha del dataset con cita | 5 | Copiar la tabla. |
| 2.3 | Tabla de variables (tipo, unidad, % faltantes y % «unknown») | 6 | Incluir resumida. |
| 2.4 | Faltantes, duplicados, atípicos IQR, distribución del objetivo | 7 | Valores de referencia: 0 NaN, 0 duplicados exactos, 11,7 % positivos; `contact` ≈ 29 % «unknown» y `poutcome` ≈ 82 %. Mención: «unknown» ≠ faltante (es texto). |
| 2.4 | 3 gráficos | 8, 9, 10 | Objetivo; tasa por `poutcome`; tasa por mes. Cada celda imprime cifras para interpretar en 1–3 líneas. |
| 2.5 / 2.6 | Texto en el cuaderno | (markdown) | Sintético: **No** (citar UCI). 5 limitaciones ya redactadas. |
| 2.7 | Muestra 80 % estratificada por objetivo × `poutcome`, semilla = grupo, tabla completo vs. muestra | 11 | Justificación: la tasa de éxito depende mucho de `poutcome`; estratificar por ambas conserva ambas proporciones. |

## 4. Requisito 3: preparación
| Req. | Qué hace el código | Celda | Qué escribir |
|---|---|---|---|
| 3.2 | Duplicados, exclusión de `duration`/`campaign`, «unknown» como categoría, one-hot, escalado (solo si aplica) | 12, 14 | Copiar la tabla de transformaciones (tamaños reales antes/después). |
| 4.3 | Partición 70/30 estratificada | 13 | Se hace antes del PCA para ajustar solo con entrenamiento. |
| 3.3 | PCA sobre entrenamiento + comparación con regresión logística | 15 | Referencia: 10 componentes de 54 para ≥ 80 %. Con PCA el ROC-AUC baja (0,763 → 0,708): **no se usa**. |
| 3.4 | 5 variables nuevas (`CONTACTADO_ANTES`, `LOG_SALDO`, `NUM_PRESTAMOS`, `MES_NUM`, `SALDO_NEGATIVO`) y su efecto con/sin ellas (CV) | 16 | **Declarar que las propuso Claude (Anthropic), 2 de diciembre de 2026.** Resultado de referencia: el efecto es casi nulo (ROC-AUC 0,7887 → 0,7888). Dígalo con honestidad: el enunciado valora resultados modestos justificados. |
| 3.5 | Tres decisiones con evidencia: (A) `class_weight`; (B) excluir `duration`; (C) `campaign` | 17 | Referencia: sin pesos, el recall cae de 0,60 a 0,23. **Con `duration` el ROC-AUC sube de 0,789 a 0,930**: eso es fuga, no mérito del modelo. |
| 3.6 | Lista `CAMBIOS` | 18 | Si no cambiaron nada, «sin cambios». |

## 5. Requisito 4: modelado
- **4.2 Métricas:** recall, precisión y F1 de la clase positiva, ROC-AUC, PR-AUC y captura en el 20 % superior. Exactitud no sirve: el clasificador de mayoría tiene 88 % de accuracy y recall 0 (celda 19).
- **4.3 Validación:** partición 70/30 estratificada (celda 13) + CV estratificada k = 5 con semilla fija **solo en entrenamiento**. La prueba se usa una vez.
- **4.4 Línea base (19):** árbol de profundidad 3, `class_weight=balanced`.
- **4.5 Alternativo (20):** `HistGradientBoostingClassifier` con búsqueda aleatoria (12 combinaciones × CV 5, ROC-AUC). La celda imprime **rangos probados y valores elegidos**.
- **Umbral:** regla declarada en `elegir_umbral`: entre los umbrales que alcanzan el recall objetivo (CV en train), el de mayor precisión. Igual para ambos modelos.
- **4.6 Fuga (21), Sí/No:** (1) ¿variables con información posterior a la decisión? **Sí**: `duration` (y `campaign`); se excluyeron, con evidencia en la celda 17. (2) ¿preprocesamiento ajustado solo con train? **Sí** (Pipeline). (3) ¿duplicados o casi duplicados entre train y test? La celda lo calcula: no hay duplicados exactos en el original, pero al quitar `duration` y `campaign` aparecen **15 filas de prueba (0,14 %)** idénticas en las 14 variables del modelo; son contactos distintos y no alteran las conclusiones. Declárelo.

## 6. Requisito 5: evaluación técnica
- **5.1 / 5.2 (celdas 22 y 23):** tabla comparativa en prueba, reporte por clase y matrices de confusión.
- **5.3 (celda 24):** el modelo se elige con la PR-AUC de **validación cruzada en train**, no con la prueba. Un párrafo.
- `artefactos/resumen_para_informe.md` trae estas tablas ya formateadas.
- Referencia (semilla 1, prueba): alternativo recall 0,621, precisión 0,352, F1 0,450, ROC-AUC 0,793; línea base recall 0,640, precisión 0,227, ROC-AUC 0,719.

## 7. Requisitos 6 y 7
- **6.1 (celda 25):** criterio vs. obtenido (Sí / No / Parcialmente por criterio y global). No cumplir el umbral no baja la nota si el procedimiento es válido y lo analizan con evidencia.
- **6.2 (celda 26):** importancia por permutación (14 variables originales). Referencia: `contact`, `month`, `poutcome`, `day`. **Ojo:** `contact`, `month` y `day` describen cuándo y cómo se contactó, no el perfil del cliente; reflejan el proceso de las campañas de 2008–2010. Es una limitación importante para escribir.
- **7.1 (celda 27):** curva de ganancia en prueba. Referencia: llamando al 20 % mejor puntuado se captura ≈ 61,5 % de las suscripciones (lift 3,1×; éxito de 36 % vs. 11,7 % base). Cítelo como «Cuaderno 1, celda 27».
- **7.2:** decisión (a quién llamar primero y a cuántos), rol (jefe/a de campañas de marketing directo) y prueba adicional (piloto A/B con datos recientes; validación temporal) son texto suyo.

## 8. Requisito 8: revisión crítica con IA (suya)
1. Registren **herramienta, fecha y consulta completa**.
2. Entréguenle el informe, tablas y la descripción del tablero; pídanle 3 párrafos: coherencia, utilidad y errores. Consulta sugerida:
   > «Actúa como revisor crítico de un proyecto CRISP-DM de clasificación sobre Bank Marketing (UCI). Te adjunto el informe y los resultados. Evalúa en 3 párrafos: (1) coherencia entre pregunta, datos, método, validación y decisión; (2) utilidad para un jefe de campañas de marketing; (3) errores, fuga de información o conclusiones no sustentadas. Numera tus observaciones.»
3. Tabla de ≥ 3 observaciones: observación · decisión (aceptada/corregida/rechazada) · **evidencia de los datos** · cambio realizado. No acepten nada sin contrastarlo con los datos.

## 9. Requisito 9: despliegue (`app.py`)
| Req. | Dónde está |
|---|---|
| 9.1 URL pública | Pasos en `README.md`. Verificar en incógnito y mantener activa hasta las notas. |
| 9.2 Resultados | Pestaña 2: métricas de **prueba** (leídas de `metricas.json`, iguales a las del cuaderno), tabla del criterio, matriz de confusión, comparación base vs. alternativo e importancia, con títulos, ejes y explicaciones. |
| 9.3 Registro nuevo | Pestaña 4: formulario o CSV (plantilla). Devuelve la **clase predicha** («Priorizar llamada» / «No priorizar») y la probabilidad, con el mismo `Pipeline`. |
| 9.4 Errores | `validar_entrada`: columnas faltantes, vacíos, no numéricos, categorías no permitidas, fuera de rango y no enteros; indica filas y cómo corregir; procesa las filas válidas; avisa extrapolaciones. |
| 9.5 Ejecución local | `README.md` + `requirements.txt`. |
| 9.6 Controles | Pestaña 3: modelo, umbral, medio de contacto, rango de edad y variable de segmentación; recalculan KPIs, curva recall/precisión, curva de ganancia y tasa por segmento. Contexto, fuente (con cita) y hallazgo con implicación en la pestaña 1. |

El `.joblib` exige **las mismas versiones** de scikit-learn/pandas/numpy en el despliegue; por eso `requirements.txt` fija versiones.

## 10. Presentación grabada (≤ 10 min, 1 min sustantivo por integrante)
Pregunta y criterio (1) → datos y muestra (1,5) → preparación, variables nuevas y por qué se excluye `duration` (1,5) → modelos y validación (1,5) → resultados y criterio (1) → demo del dashboard: mover umbral y filtros, leer la curva de ganancia, ingresar un cliente y un CSV con error (3) → decisión, utilidad y límites (1).

## 11. Lista de verificación final
- [ ] `GRUPO` editado y cuaderno ejecutado sin errores (*Restart & Run All*).
- [ ] Interpretaciones de los gráficos (celdas 8–10) calzan con sus resultados.
- [ ] Criterio de éxito acordado antes de ver resultados.
- [ ] `artefactos/` y `requirements.txt` regenerados y subidos al repositorio.
- [ ] URL probada en incógnito; formulario y CSV funcionando en la app publicada.
- [ ] Informe ≤ 5 páginas (Calibri/Arial 11, márgenes 2,5 cm), portada (integrantes, dataset, URL) y anexos (preguntas CRISP-DM, consulta a IA, contribuciones y uso de IA).
