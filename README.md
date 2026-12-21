# Del Combine a la NFL

Mi parte del proyecto final de Machine Learning del Equipo 7, Samsung Innovation Campus, con los datos del NFL Big Data Bowl 2027.

## Preguntas

- **Consolidación (clasificación).** Con datos de antes de la temporada, predecir si un novato jugará 100 o más jugadas de ofensiva o defensiva en la temporada regular de su año de novato.
- **Velocidad en partido (regresión).** Con las pruebas del Combine, predecir la velocidad típica de un jugador en los partidos, en yardas por segundo.

## Resultados con la generación 2025

Los modelos se entrenaron con los novatos de 2023 y 2024. La generación 2025 se usó solo para la prueba final.

| Modelo | Resultado en 2025 |
|---|---|
| Consolidación: regresión logística | 81.5% de aciertos con los 173 novatos y 85.9% en los 149 donde el modelo está seguro. AUC de 0.887. |
| Velocidad en partido: regresión lineal | Error medio de 0.310 yardas por segundo y R² de 0.925. 57 de 61 jugadores (93.4%) quedan a menos de 10% de su velocidad real. |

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
| `docs/` | Documento de alcance, documento de la etiqueta, documento de modelos y experimentos del 17 de diciembre, documento de los modelos finales y notebooks 05 a 08 en PDF |

En el notebook 04 la etiqueta todavía se llama "Profesional o no". A partir del notebook 05 se llama Consolidación.

## Cómo correrlo

1. Instalar [uv](https://docs.astral.sh/uv/) y correr `uv sync` en la carpeta del repositorio.
2. Descargar los datos desde la página del concurso en Kaggle y descomprimirlos en `data/nfl_bdb_2027/nfl-big-data-bowl-2027/`. Los datos no vienen en el repositorio.
3. Generar las tablas con `uv run python 03_eda_idea2.py` y con el notebook 04.
4. Abrir los notebooks con `uv run --with jupyter jupyter lab` y correrlos en orden.

Los notebooks están guardados con sus resultados.
