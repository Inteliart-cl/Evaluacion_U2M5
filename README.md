# Evaluación U2M5 de Deep Learning

· Priorización de ensayos de viscosidad en malta.

El caso usa datos simulados y una regresión para ordenar los lotes. Un ensayo
de 1,60 cP o más identifica un lote alto. La decisión consiste en priorizar 12
de cada 48 lotes, con el número de lotes altos encontrados como métrica principal.

## Verificar la entrega guardada

Desde la carpeta del proyecto, con NumPy, pandas y scikit-learn instalados,
ejecuta `python verificar_entrega.py`. Esta comprobación regenera las muestras
en memoria y verifica la selección sobre las fichas de validación. Reajusta
Ridge, recalcula la prioridad y las métricas de los cuatro métodos a partir
de las predicciones guardadas, y comprueba los intervalos por bloques y los
subgrupos. Trabaja en modo de lectura y no requiere Keras ni PyTorch.

## Ejecutar en VS Code

Abre la carpeta en VS Code. En Windows, desde su terminal PowerShell, instala las
dependencias con un Python compatible con Keras y PyTorch. La corrida entregada usó
Python 3.14 para entrenar en CPU y Python 3.12 para generar los CSV.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generar_particiones.py
.\.venv\Scripts\python.exe seleccionar.py --trabajadores 4
.\.venv\Scripts\python.exe generar_reserva.py
.\.venv\Scripts\python.exe evaluar_reserva.py
```

Los datos se incluyen en `datos/`. Si conservas esos CSV, puedes omitir los dos
comandos de generación. La búsqueda evalúa 30 configuraciones de cinco semillas
y puede tomar varios minutos. Usa `--trabajadores 1` en equipos con memoria
limitada. La semilla del modelo final es 2026. Pequeñas diferencias de cómputo
pueden variar con las versiones y el equipo.

`evaluar.py` contiene la comparación preliminar de cuatro redes, evaluada con
`datos/prueba.csv` (semilla 52023). Los resultados del informe usan otro conjunto
de prueba, la reserva de semilla 52024 (`datos/reserva_52024.csv`), que se evaluó
después de fijar la selección.

## Código y evidencias

| Archivo o carpeta | Contenido |
|---|---|
| `generar_calidad_malta.py`, `generar_particiones.py`, `generar_reserva.py` | Simulador, semillas y construcción de muestras |
| `ajustar.py`, `seleccionar.py` | Imputación comparada, redes, cinco semillas y Ridge, con selección solo en validación |
| `evaluar_reserva.py` | Reajuste reproducible con semilla fija y evaluación en los 1.536 lotes de prueba (reserva) |
| `datos_evaluacion.py` | Lectura, preprocesamiento, decisión con cupo y métricas compartidas |
| `diagnosticos.py`, `graficos_evaluacion.py` | Grupos, bootstrap por bloques, regresión y gráficos |
| `verificar_entrega.py` | Verificación de los datos, la selección y las métricas de las evidencias |
| `evidencias_finales/seleccion.json` | Configuración final, cinco semillas por candidata y resultado de cada ajuste |
| `evidencias_finales/tabla_validacion.csv`, `ensayos.csv`, `ridge_validacion.csv`, `imputaciones.csv` | Comparaciones de validación |
| `evidencias_finales/resultado.json`, `reserva_metricas.csv`, `lotes_reserva.csv` | Resultados de la reserva y prioridad por lote |
| `evidencias_finales/bootstrap.csv`, `subgrupos.csv`, `dependencia.csv`, `importancia.csv` | Incertidumbre, diagnóstico e interpretación |
| `evidencias_finales/ridge_importancia_validacion.csv` | Permutación en validación para el modelo de referencia recomendado |
| `evidencias_finales/*.png` | Figuras usadas en el informe INACAP |

El informe Word incluye una matriz de los 13 indicadores con la evidencia, la
sección y la página. La interpretación corresponde a la simulación y está orientada a evaluar
la priorización antes de un piloto con ensayos reales.

