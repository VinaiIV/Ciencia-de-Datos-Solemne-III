# Priorización de llamadas de marketing bancario · Solemne III

Proyecto CRISP-DM con clasificación sobre **Bank Marketing** (UCI) y dashboard interactivo en **Streamlit + Plotly**.

**Cita de los datos:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

## Contenido
| Archivo | Para qué sirve |
|---|---|
| `banco.py` | Lógica compartida: carga, muestra, preprocesamiento (Pipeline), modelos, métricas, validación de entradas |
| `01_proyecto_banco.ipynb` | Cuaderno con las fases 1–7 y el guardado de artefactos |
| `app.py` | Dashboard Streamlit |
| `artefactos/` | Generado por el cuaderno: `modelo_final.joblib`, `metricas.json`, `test_scores.csv`, `resumen_para_informe.md` |
| `requirements.txt` | Dependencias (el cuaderno lo reescribe con las versiones exactas usadas) |
| `data/` | `bank-full.csv` y `bank-names.txt` (documentación original de UCI) |
| `GUIA_INFORME.md` | Explicación del código por requisito para redactar el informe |

## Ejecutar localmente
1. Python 3.10 o superior. Cree un entorno e instale dependencias:
   ```bash
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install jupyterlab                                  # para abrir el cuaderno
   ```
2. **Configure el número de grupo:** en `banco.py` cambie `GRUPO = 1` por el número real (es la semilla de todo).
3. **Datos:** `data/bank-full.csv` ya viene incluido. Si no existe, el código los descarga con `ucimlrepo`:
   ```python
   from ucimlrepo import fetch_ucirepo
   bank_marketing = fetch_ucirepo(id=222)
   X = bank_marketing.data.features
   y = bank_marketing.data.targets
   ```
4. Abra `01_proyecto_banco.ipynb` y ejecute **Kernel → Restart & Run All**. Esto genera `artefactos/` y actualiza `requirements.txt`.
5. Lance el dashboard:
   ```bash
   streamlit run app.py
   ```

## Publicar en Streamlit Community Cloud
1. Suba a GitHub (repositorio **público**): `app.py`, `banco.py`, `requirements.txt` y la carpeta `artefactos/` (con `modelo_final.joblib`, `metricas.json`, `test_scores.csv`). El dataset no es necesario para la app.
2. En <https://share.streamlit.io> → *Create app* → elija el repositorio, rama y `app.py` como archivo principal.
3. En *Advanced settings* elija una versión de Python compatible con la usada para entrenar.
4. Verifique que la URL abra **sin iniciar sesión** (ventana de incógnito) y deje la app activa hasta la publicación de notas.

> **Importante:** el modelo está serializado con `joblib`; la app debe usar las **mismas versiones** de scikit-learn/pandas/numpy que el cuaderno.
> Por eso el cuaderno escribe `requirements.txt` con versiones exactas. Si cambia de versión, vuelva a ejecutar el cuaderno.

## Uso del dashboard
1. **Contexto y hallazgo:** problema, fuente (con cita) y hallazgo principal con su implicación.
2. **Resultados del modelo:** métricas sobre el conjunto de prueba, matriz de confusión, comparación con la línea base e importancia de variables.
3. **Explorar:** controles de modelo, umbral, medio de contacto, edad y variable de segmentación; todo se recalcula (métricas, curva de ganancia, tasa por segmento).
4. **Cliente nuevo:** formulario o CSV (plantilla descargable). Valida datos faltantes, no numéricos, categorías no permitidas y fuera de rango sin detener la app.

## Decisión metodológica clave
`duration` (duración de la llamada) y `campaign` **no se usan**: no se conocen antes de llamar. UCI recomienda descartar `duration` en modelos realistas.
El cuaderno muestra cuánto inflaría el desempeño (celdas de decisiones y de fuga).

## Declaración de uso de IA
Se usó IA para programar, para proponer variables nuevas (req. 3.4) y para la revisión crítica (req. 8). Detallar herramienta y fecha en el informe.
