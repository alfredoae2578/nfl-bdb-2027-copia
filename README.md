# Del Combine a la NFL

Mi parte del proyecto final de Machine Learning del Equipo 7, Samsung Innovation Campus, con los datos del NFL Big Data Bowl 2027.

## Modelo 1: consolidado

| Nombre del modelo | Regresión logística con 19 variables para predecir `consolidado` |
|:---|:---|
| **Problemática** | De los novatos que pasan por el Combine, la mitad no llega a 100 jugadas en su primera temporada. Antes de la semana 1, un equipo o un analista todavía no sabe quiénes van a tener un lugar en la rotación. Las pruebas físicas del Combine casi no lo anticipan: solo con ellas se acierta entre 56% y 61%. |
| **Solución que plantea** | Calcular la probabilidad de que cada novato llegue a 100 jugadas, juntando lo que ya se sabe antes de la semana 1: en qué turno del Draft lo eligieron, su edad, su posición y cómo lo usó su equipo en la pretemporada. |
| **Qué predice** | `consolidado`: 1 si el novato juega 100 jugadas o más de ofensiva o defensiva en la temporada regular de su primer año, y 0 si no. Un titular juega unas mil, así que 100 significa tener un lugar en la rotación. |
| **Datos** | NFL Big Data Bowl 2027: 337 novatos de 2023 y 2024 para entrenar y validar, y 173 de 2025 para probar. |
| **Qué recibe** | Turno del Draft (1 variable), edad (1), posición (5), uso en pretemporada (8) y contexto de esas jugadas, como el marcador (4). |
| **Cómo se probó** | Compitió con otros siete modelos en las mismas 50 particiones de 2023 y 2024. Se mide con accuracy, el porcentaje de aciertos. Adivinar da 50%. |
| **Resultado** | 80.6% en validación y 81.5% en 2025 (141 de 173 novatos). En los 149 novatos donde el modelo está seguro, 85.9%. |
| **Límites** | No ve lesiones ni cambios de plantilla durante la temporada. Indica a quién le darán oportunidad, no quién es mejor jugador. Los resultados de 2025 pueden salir un poco altos, porque esa generación se consultó durante la exploración; la medida más estricta, sin 2025, da 77.1%. |

## Modelo 2: velocidad en partido

| Nombre del modelo | Regresión lineal para predecir la velocidad en partido |
|:---|:---|
| **Problemática** | Los equipos de la NFL le dan mucho peso a la carrera de 40 yardas del Combine para elegir jugadores. No se sabe cuánta de esa velocidad aparece después en los partidos ni qué prueba la anticipa mejor en cada posición. |
| **Solución que plantea** | Predecir la velocidad que el jugador alcanzará en los partidos con su velocidad máxima en el Combine, su peso y su posición. Cada grupo de posición tiene su propia relación entre las dos velocidades. |
| **Qué predice** | La velocidad típica en partido, en yardas por segundo: la mediana de la velocidad más alta de cada partido. Una yarda por segundo son 3.29 km/h. |
| **Datos** | NFL Big Data Bowl 2027: 180 jugadores de 2023 y 2024 para entrenar y validar, y 61 de 2025 para probar. |
| **Qué recibe** | Velocidad máxima del sensor en la carrera de 40 yardas, grupo de posición y peso. |
| **Cómo se probó** | Con 50 particiones de 2023 y 2024, contra una regla simple y contra otros modelos. Se mide con el error promedio y con el porcentaje de jugadores a menos de 10% de su velocidad real. |
| **Resultado** | Error de 0.271 yardas por segundo en validación y 0.310 en 2025. En 2025, 57 de 61 jugadores (93.4%) quedan a menos de 10% de su velocidad real; con la regla simple son 91.8%. |
| **Límites** | Buena parte del acierto viene de la posición: el promedio de cada grupo ya deja a 82.0% de los jugadores a menos de 10%. En la línea ofensiva ninguna prueba del Combine anticipa la velocidad en partido. Los resultados de 2025 pueden salir un poco altos, porque esa generación se consultó durante la exploración. |

## Archivos

| Archivo | Contenido |
|---|---|
| `02_histogramas_ideas_1_a_3.ipynb` | Histogramas para comparar las tres ideas iniciales |
| `03_eda_idea2.py` | Análisis exploratorio de la idea 2; genera `tabla_idea2.csv` y las figuras de `figuras_eda_idea2/` |
| `04_profesional_o_no.ipynb` | EDA, características y tratamiento de la etiqueta; genera `tabla_profesional.csv` |
| `05_modelo_consolidacion.ipynb` | Modelo de consolidación |
| `06_modelo_velocidad_en_partido.ipynb` | Modelo de velocidad en partido |
| `07_modelo_consolidacion_avanzado.ipynb` | Consolidación con la predicción hecha antes del primer partido de temporada regular |
| `08_modelos_avanzados.ipynb` | Redes neuronales, TabPFN y otros modelos para las dos preguntas |
| `docs/` | Documento de alcance, documento de la etiqueta, documento de modelos y experimentos del 17 de diciembre, documento de los modelos finales, tabla con todos los experimentos y notebooks 05 a 08 en PDF |

En el notebook 04 la etiqueta todavía se llama "Profesional o no". A partir del notebook 05 se llama Consolidación.

## Cómo correrlo

1. Instalar [uv](https://docs.astral.sh/uv/) y correr `uv sync` en la carpeta del repositorio.
2. Descargar los datos desde la página del concurso en Kaggle y descomprimirlos en `data/nfl_bdb_2027/nfl-big-data-bowl-2027/`. Los datos no vienen en el repositorio.
3. Generar las tablas con `uv run python 03_eda_idea2.py` y con el notebook 04.
4. Abrir los notebooks con `uv run --with jupyter jupyter lab` y correrlos en orden.

Los notebooks están guardados con sus resultados.
