# Clasificación de diabetes con Python y Streamlit

**Aprendizaje automático · scikit-learn · pandas · Streamlit**

¿Qué cambia al clasificar los mismos registros con una red neuronal y un conjunto de árboles de decisión? Este proyecto académico entrena ambos modelos con las mismas 16 variables y compara sus resultados sobre una partición común de prueba.

[Aplicación](app.py) · [Notebook de entrenamiento](01_entrenamiento.ipynb) · [Métricas del experimento](resultados/tabla_comparativa_modelos.csv)

> [!NOTE]
> Los resultados describen un ejercicio de clasificación en un conjunto de datos concreto. La aplicación carece de validación clínica. Para explorar la interfaz, usa ejemplos ficticios.

## Resultados del informe

| Modelo | Exactitud | F1 | Área bajo la curva ROC |
| --- | ---: | ---: | ---: |
| Red neuronal multicapa (32, 16) | 94,23 % | 0,9516 | 0,9953 |
| Gradient Boosted Trees | 99,04 % | 0,9921 | 1,0000 |

En esta partición, los árboles obtuvieron **4,81 puntos porcentuales más de exactitud**. El resultado corresponde a una sola división de los datos. Para evaluar la estabilidad de esa diferencia haría falta repetir la comparación en otras particiones o en un conjunto independiente.

## Cómo se realiza la comparación

1. [`app.py`](app.py) carga `diabetes_data_es_GOLD.csv` y codifica la variable objetivo `TieneDiabetes`.
2. Se reserva el 20 % de los registros para las pruebas con una división estratificada y semilla `42`.
3. `StandardScaler` aprende la media y la desviación de cada variable del conjunto de entrenamiento. La misma transformación se aplica al conjunto de prueba.
4. La red usa dos capas ocultas de 32 y 16 neuronas, activación ReLU y parada temprana. El segundo modelo combina 100 árboles con profundidad máxima de 5.
5. La aplicación calcula la exactitud, F1 y el área bajo la curva ROC para cada modelo.

## Ejecutar en local

Desde la raíz del repositorio, crea un entorno virtual de Python.

```bash
python -m venv .venv
```

Actívalo con `source .venv/bin/activate` en macOS o Linux, o con `.\.venv\Scripts\Activate.ps1` en PowerShell. Instala las [dependencias](requirements.txt) y abre la aplicación.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

En la primera carga se entrenan los modelos. Streamlit reutiliza el resultado mediante `st.cache_resource` durante las interacciones siguientes.

## Reproducir y publicar

El [notebook](01_entrenamiento.ipynb) contiene el entrenamiento. La carpeta `resultados/` reúne las tablas de métricas, correlaciones e importancia de variables. Las capturas y el informe completo se distribuyeron aparte en la entrega académica.

Para desplegar en Streamlit Community Cloud, crea una aplicación desde este repositorio, selecciona `app.py` como archivo principal y pulsa **Deploy**. El archivo `URL_Streamlit.txt` permite registrar el enlace generado. Consulta `README_INSTRUCCIONES.txt` para ver los pasos de la entrega.
