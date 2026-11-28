# E9 — Ablaciones y huecos de evidencia

| Campo | Valor |
|---|---|
| **Estado** | Pendiente |
| **Fecha** | — |
| **Commit / rama** | `main` |
| **Evidencia** | Flags de `src/train.py`; [`docs/pipeline/training.md`](../pipeline/training.md) |
| **Datos** | Los que correspondan a cada ablación |
| **Configuración** | Ver tabla |
| **Comando** | Ver tabla |

## Hipótesis

El rediseño con backbone preentrenado, COCOInpaint y loss auxiliar tiene varias
decisiones que todavía no están respaldadas por una comparación controlada. Esta
ficha lista lo que falta y cómo cerrarlo.

## Ablaciones disponibles en el código

| ID | Ablación | Flag | Qué mide |
|---|---|---|---|
| E9a | ¿Aportan los mapas? | `--channels maps` vs `maps+rgb` | si el modelo detecta la edición o la firma del generador |
| E9b | ¿Aporta el prior de TruFor? | `--no-score` | cuánto depende el modelo del score global |
| E9c | ¿Aporta el residual? | `--no-residual` | si el prior como suma ayuda o crea un atajo |
| E9d | ¿Aporta la loss auxiliar? | `--aux-weight 0` vs `0.5` vs `1.0` | si la rama propia aprende algo |
| E9e | ¿Qué backbone conviene? | `--backbone swin_t/vit_s16/vit_b16/convnext_t` | arquitectura con los mismos datos |
| E9f | ¿Cuánto fine-tuning? | `--ft linear/partial/full` | transfer vs fine-tuning |
| E9g | ¿Cuánto importa el seed? | `--seed 0/1/2` | estabilidad del AUC y del umbral |
| E9h | ¿Generaliza fuera de dominio? | `eval.py --dataset coco --split all` | COCOInpaint como test externo |

## Qué falta para que E4 deje de ser “reportado”

- `runs/<id>/config.json`, `log.csv`, `metrics.json`, `predictions.csv` y
  `best.pt` de cada corrida.
- El comando exacto y el seed.
- La versión del manifest y del split (`runs/splits.json`).
- La tabla comparativa `linear` vs `partial` vs `full`.
- La tabla por dataset y el test cross-dataset.
- Las figuras de evaluación (`metricas.png`, `galeria.png`).

## Qué falta en el repo en general

No se conservan:

- `runs/`, `cache/`, `packed/` ni `third_party/`.
- `log.csv`, `metrics.json`, `predictions.csv` o checkpoints.
- El conjunto de 21 imágenes de E1.
- Los CSV del barrido de preprocesamiento.
- La configuración exacta, seed y comando de las corridas E2–E5.
- Resultados de `linear` vs `partial` vs `full`.
- Resultados cross-dataset.
- Repeticiones con distintas seeds.

## Prioridad sugerida

1. **E4a/E4f**: correr `linear`, `partial` y `full` con el mismo manifest y seed.
2. **E9g**: repetir el mejor modo con 3 seeds y reportar media ± desvío.
3. **E9a/E9b**: ablación `--channels maps --no-score --no-residual` para separar
   edición de firma del generador.
4. **E9h**: evaluar en COCOInpaint con `--split all --dataset coco`.
5. **E1**: portar `preproc_test.py` y `log05` a `main` si se quiere conservar el
   experimento de preprocesamiento.

## Cómo cerrar un hueco

Cuando se corra una ablación:

1. Crear la ficha `E<n>-<slug>.md` con la plantilla.
2. Guardar `config.json`, `log.csv`, `metrics.json`, `predictions.csv` y
   `best.pt` en `runs/<id>/`.
3. Anotar el comando exacto y el seed.
4. Copiar las figuras relevantes a `docs/results/` si se van a citar.
5. Actualizar la tabla de `docs/experiments/README.md`.
