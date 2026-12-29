# DengueSense 🦟

**Tablero en línea:** https://adrianojmg7.github.io/DengueSense/

**Pronóstico semanal de dengue y alertas de brote por departamento en el Perú, con 1 a 4 semanas de anticipación.**

En 2023 y 2024 el Perú vivió las peores epidemias de dengue de su historia, con más de 250 000 casos al año. La respuesta suele ser reactiva: se actúa cuando los casos ya superaron el canal endémico. DengueSense pronostica los casos semanales de 17 departamentos con aprendizaje automático. **El modelo final es XGBoost sin clima**: usa los casos de las semanas previas y la estacionalidad. También se entrenaron versiones con clima e Índice Costero El Niño (ICEN), para medir si mejoran el pronóstico y explicar con SHAP qué factores climáticos pesan en cada región. Una red LSTM se probó como extensión.

**Para ver los resultados sin instalar nada:** abre [`DengueSense.html`](DengueSense.html) con doble clic. Tiene un mapa de riesgo y gráficos interactivos, con los datos y Plotly.js incrustados. Solo el mapa necesita conexión: Plotly descarga de `cdn.plot.ly` un archivo de geografía y, sin él, el mapa sale en blanco. El resto del tablero funciona sin internet. El artículo completo está en [`docs/articulo/`](docs/articulo/), en Word y PDF y en formato IEEE.

## Resultados principales

| Pregunta | Resultado |
|---|---|
| ¿Se puede pronosticar? | Sí. XGBoost aprendiendo el **cambio** semanal de casos supera a la persistencia en 9 a 13 de 17 departamentos (2016–2024). En **2025**, un año que ningún modelo vio, la supera en 11 a 13 de 17, con una mejora mediana de ~3 %. La excepción es Piura a 3–4 semanas: el modelo sobreestima la subida estacional que aprendió de años epidémicos |
| **H1:** ¿los factores climáticos cambian por región? | **Sí.** En la costa norte domina la temperatura; en la selva, la humedad, la lluvia y el viento (SHAP) |
| **H2:** ¿el clima mejora el pronóstico? | **No de forma consistente.** Con 9 años de prueba, el clima reduce el error en solo 8 a 11 de 17 departamentos, con una mejora mediana de −1,3 % a +1,6 % |
| **H3:** ¿el desempeño cae en periodos atípicos? | **Sí.** En Lima (dengue emergente en 2023), un modelo con solo la historia local falla; uno entrenado con la costa reduce el error un 30 % |
| Alertas de brote | Avisar que un brote **sigue** es fácil (≈ 90 % de recall y precisión). Anticipar un brote **nuevo** es difícil: a 2–4 semanas, los modelos anticipan el 12–20 % de los 134 brotes nuevos y ninguno supera a la persistencia (hasta 25 %) |

![Casos observados y pronosticados en 2025 en Piura, Loreto y San Martín](outputs/fuera_de_muestra_2025.png)

*Prueba fuera de muestra: pronóstico a 2 semanas para 2025, con casos provisionales que el modelo nunca usó. El XGBoost sin clima supera a la persistencia en 12 de 17 departamentos con esa anticipación.*

![Peso de cada factor climático por departamento según SHAP](outputs/fase3_shap_categorias.png)

*Peso de cada factor climático a 2 semanas (SHAP): la temperatura destaca en Piura (51 %) y Lambayeque (65 %); en la selva el peso se reparte entre humedad, lluvia y viento. SHAP muestra asociaciones, no causalidad.*

Más detalle en el artículo y en [`docs/notas.md`](docs/notas.md), que registra cada decisión y sus cifras.

## Estructura

```
DengueSense.html          interfaz completa en un solo archivo (abrir con doble clic)
index.html, .nojekyll     publicación en GitHub Pages; index.html redirige a DengueSense.html
app/                      la misma interfaz en Streamlit
  tablero.py, LEEME.md    aplicación y su guía
  peru_departamental.geojson   límites de los departamentos para el mapa
.streamlit/config.toml    tema de la interfaz en Streamlit
scripts/                  limpieza, panel y utilidades
  01_importar.py ... 06_modelado_prep.py   limpieza y panel celda × semana
  07_panel_region.py      panel departamento × semana (clima ponderado, población, incidencia)
  10_validacion_externa.py  comparación con OpenDengue y el Minsa
  11_verificar_supuestos.py comprobación de mm4_lag2, anomalías, ICEN y calendario
  12_exportar_interfaz_html.py  genera DengueSense.html
  plantilla_interfaz.html   plantilla que usa el script 12
  comun.py, modelado.py   división temporal, regiones y funciones de modelado compartidas
  articulo/               genera las figuras, tablas y el Word del artículo
notebooks/
  08_lineas_base           persistencia, promedio estacional y regresión
  09_xgboost_shap          XGBoost con y sin clima, y SHAP por región
  11_alertas_y_validacion_temporal   validación de origen móvil 2016–2024 y alertas de brote
  12_lima_dengue_emergente           Lima y El Niño costero de 2023
  13_modelos_finales_y_pronostico    modelos finales, prueba 2025 y pronóstico 2026
  14_lstm                  extensión: red LSTM
outputs/                  métricas (CSV) y figuras
docs/
  notas.md, diccionario.csv   decisiones, hallazgos y diccionario de datos
  articulo/                   artículo IEEE (Word y PDF)
data/
  external/               población del INEI (en git)
  raw/, interim/, processed/   datos pesados (no se suben a git; ver abajo)
modelos/                  modelos entrenados por el notebook 13 (no se suben a git)
requirements.txt          dependencias de Python
```

## Cómo reproducirlo

**1. Entorno** (Python 3.11 o superior):
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# para el LSTM en CPU, si pip no encuentra torch:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**2. Datos.** Los archivos pesados no están en git. Colócalos en `data/raw/`:
- `datos_abiertos_vigilancia_dengue_2000_2024.csv` y `datos_abiertos_vigilancia_dengue_2000_2025.csv`, del CDC-MINSA ([datos abiertos](https://www.datosabiertos.gob.pe/dataset/vigilancia-epidemiol%C3%B3gica-de-dengue)).
- Cuatro tablas ya preparadas; los scripts las leen, pero no las descargan ni las generan:

| Archivo | Contenido | Fuente |
|---|---|---|
| `clima_celda_semana.csv` | Clima semanal en 181 celdas de grilla, 2010–2024, con rezagos y anomalías ya calculados | No está documentada |
| `icen_mensual.csv` | ICEN mensual 2009–2024 y sus rezagos | El índice es del ENFEN; no está documentado de dónde se descargó la tabla ni quién calculó los rezagos |
| `mapa_ubigeo_celda.csv` | Celda de clima asignada a cada uno de 660 distritos | No está documentada |
| `distritos_dengue_centroides.csv` | Coordenadas, casos 2011–2024 e indicadores sociales de 660 distritos | No está documentada; el [diccionario](docs/diccionario.csv) solo atribuye al INEI los indicadores de IDH y pobreza |

La población del INEI ya está en `data/external/`.

**3. Limpieza y panel:**
```powershell
python scripts/01_importar.py
python scripts/02_casos.py
python scripts/03_clima.py
python scripts/04_icen.py
python scripts/05_panel.py
python scripts/06_modelado_prep.py
python scripts/07_panel_region.py
python scripts/10_validacion_externa.py      # opcional, descarga OpenDengue
python scripts/11_verificar_supuestos.py     # opcional
```

**4. Modelos.** Ejecuta los notebooks en orden: 08, 09, 11, 12, 13 y 14. El 09 tarda unos 15 minutos. El 11 entrena la primera vez, en unos 30 minutos, y guarda sus predicciones en `data/processed/`; después las reutiliza, salvo que pongas `REENTRENAR = True`.
```powershell
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 08_lineas_base.ipynb
```

**5. Interfaz y artículo**, desde la raíz del repositorio (`cd ..` si vienes del paso 4):
```powershell
streamlit run app/tablero.py                  # interfaz en el navegador
python scripts/12_exportar_interfaz_html.py   # regenera DengueSense.html
python scripts/articulo/generar_material.py   # figuras y tablas del artículo
```

## Limitaciones
- Los datos abiertos tienen algo menos de casos que el total oficial: −3 % a −6 % en años epidémicos.
- Los modelos suponen que los casos recientes ya están completos; en la práctica llegan con retraso de notificación.
- El clima es el promedio de celdas de unos 55 km y le faltan el punto de rocío y la presión.
- La población de 2010–2017 es estimada.
- Lima se analiza aparte porque su epidemia es reciente.

## Equipo
Universidad Nacional Mayor de San Marcos, Facultad de Ingeniería de Sistemas e Informática.
- Adriano Jesús Medrano Garay · adriano.medrano@unmsm.edu.pe
- Julio Daniel Chavez Huamani · julio.chavezh@unmsm.edu.pe
- Oder Pedro Quincho Cordova · oder.quincho@unmsm.edu.pe

## Fuentes y licencias
CDC-MINSA, datos abiertos de vigilancia de dengue (ODC-By) · ENFEN, Índice Costero El Niño · INEI, población proyectada · OpenDengue (validación) · mapa de departamentos: *peru-geojson* (MPL-2.0).
