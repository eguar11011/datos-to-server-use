# Resultados de inferencia SQL con los esquemas suministrados

Esta carpeta contiene las salidas de la corrida completada el 1 de diciembre de 2026 usando el archivo proporcionado por el usuario `Datos_esquemas_entrenados.zip`, cuyo contenido es `Datos_esquemas_entrenados.csv`.

El nombre «esquemas_entrenados» identifica ese archivo de entrada; no indica que se haya entrenado un modelo en este repositorio. Se utilizaron sus predicciones de esquemas como entrada para generar SQL con tres modelos preentrenados. Las preguntas y los identificadores se contrastaron con `master_dataset.parquet`, y los elementos del esquema se resolvieron contra `schemas.json`.

## Salidas

| Modelo | Spider validation | BIRD validation | Total |
|---|---:|---:|---:|
| Qwen2.5-Coder-7B-Instruct | 1.034 | 1.534 | 2.568 |
| Qwen2.5-7B-Instruct | 1.034 | 1.534 | 2.568 |
| Aya Expanse 8B | 1.034 | 1.534 | 2.568 |
| Total | 3.102 | 4.602 | 7.704 |

Todas las filas tienen estado `generated`. Esta corrida no incluye Catastro.

Cada directorio `<modelo>/<dataset>_validation_<huella>/` contiene:

- `predictions.jsonl`: una fila por pregunta, con SQL generado (`sql_generated`), salida original, identificadores, estado, tokens y tiempo de generación.
- `manifest.json`: selección de ejemplos, modelo y revisión, configuración de generación y huellas de la corrida.

## Procedencia y alcance

Los archivos `logs/paralelo._21__fpd/preparacion.json` y `logs/paralelo._21__fpd/resumen.json` conservan la procedencia y los conteos originales. Sus rutas absolutas corresponden al servidor donde se ejecutó la inferencia.

La preparación registró 13 entradas JSON recuperadas, 19 preguntas sin elementos válidos coincidentes en el catálogo y 1.025 preguntas con algún identificador no resuelto. El detalle está en `preparacion.json`.

**Estas salidas no tienen una evaluación de acierto incluida.** El estado `generated` confirma generación, no corrección del SQL. Las métricas de la corrida anterior de `resultados_inferencia_schema_linking` no corresponden a estos resultados.

El ZIP de entrada no se incluye en esta publicación de resultados. La huella SHA-256 registrada para las predicciones de entrada es `9388be8ece7ac6d9491939d56f3baf15cb9074b68bdacabcb033298964748c99`.
