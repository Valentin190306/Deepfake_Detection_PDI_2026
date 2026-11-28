# Experimentos

Registro de los experimentos del proyecto. La regla es simple: **no inventar
números**. Cada ficha declara qué evidencia existe, qué se puede reproducir y
qué quedó solo como anécdota.

## Cómo leer el estado

| Estado | Significado |
|---|---|
| **Medido** | Hay números concretos en README, commits o código, y el procedimiento se puede reconstruir |
| **Reportado** | Hay una conclusión escrita, pero no quedaron logs, métricas ni checkpoints |
| **Perdido** | Se sabe que se hizo, pero no hay números ni configuración recuperable |
| **Pendiente** | El código existe, pero no hay evidencia de que se haya corrido |

Un experimento **medido** no es automáticamente un resultado final: puede haber
sido medido sobre pocas imágenes, con un solo seed o sin artefactos guardados.
Cada ficha aclara ese límite.

## Índice

| ID | Experimento | Evidencia | Estado |
|---|---|---|---|
| [E0](E0-trufor-baseline.md) | TruFor solo: muestras oficiales y casos sintéticos | `testing:README.md`, `scripts/make_pruebas.py` | Medido |
| [E1](E1-preproc-sweep.md) | Barrido de preprocesamiento antes de TruFor | `testing:scripts/preproc_test.py`, `local:src/detect.py` | Medido, frágil |
| [E2](E2-vit-scratch.md) | ViT desde cero + prior residual de TruFor | `ee3c8ff`, [training](../pipeline/training.md) | Reportado |
| [E3](E3-aux-loss.md) | Loss auxiliar para evitar el atajo del prior | `996110d`, [training](../pipeline/training.md) | Reportado |
| [E4](E4-swin-coco.md) | Swin-T preentrenado + COCOInpaint + `linear/partial/full` | `main`, [training](../pipeline/training.md) y [evaluación](../pipeline/evaluation.md) | Código completo, sin runs |
| [E5](E5-local-inpaintcoco.md) | Pipeline local solo con InpaintCOCO | `local:scripts/train_local.py` | Reportado, sin métricas |
| [E6](E6-content-grouping.md) | Agrupamiento por contenido vs por nombre | `9b4c315`, [datos](../pipeline/data.md) | Medido |
| [E7](E7-pairs-balanced.md) | `--pairs balanced` vs manifest completo | `493183c`, [datos](../pipeline/data.md) | Medido |
| [E8](E8-threshold.md) | Umbral por balanced accuracy vs F1 | `996110d`, [evaluación](../pipeline/evaluation.md) | Medido, anecdótico |
| [E9](E9-pendientes.md) | Ablaciones y huecos de evidencia | `main`: flags de `train.py` | Pendiente |

## De dónde sale cada cosa

| Rama | Aporta |
|---|---|
| `main` | Pipeline actual, E2–E4 y E6–E8; el código de E9 |
| `local` | Variante `log05`, umbrales calibrados de E1 y el runner de E5 |
| `testing` | E0, el script de E1 y la documentación del detector TruFor-only |

Las ramas `local` y `testing` todavía no están fusionadas. Por eso algunas fichas
apuntan a archivos que no están en `main`; se indica explícitamente en cada una.

## Convenciones

- Una ficha por experimento: `E<n>-<slug>.md`.
- El número no se reutiliza aunque el experimento se descarte.
- Si un experimento tiene varias corridas, se agregan como subsecciones dentro
  de la misma ficha (`Corrida 1`, `Corrida 2`, ...).
- Todo resultado debe indicar: datos, comando, seed, artefactos y estado.
- Si no hay artefactos, se escribe **"reportado, no reproducible"**; no se
  completan números faltantes por inferencia.

## Qué falta

El repo no conserva `runs/`, `cache/`, `packed/` ni checkpoints. Tampoco hay
`log.csv`, `metrics.json` o `predictions.csv` de las corridas de entrenamiento.
El detalle está en [E9 — pendientes](E9-pendientes.md).
