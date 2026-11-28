# Pipelines históricos

Esta página separa lo que **fue** del pipeline actual. Sirve para leer el repo sin
confundir ramas viejas con el flujo de `main`.

## Resumen

| Pipeline | Dónde vive | Estado | Qué aporta |
|---|---|---|---|
| TruFor solo | `testing` | Histórico, no fusionado | E0, E1 y la documentación del detector |
| ViT desde cero + prior | `main` (control) | Reemplazado, sigue como `--backbone scratch` | E2 y E3 |
| Runner local con InpaintCOCO | `local` | Histórico, no fusionado | E5 y los umbrales de E1 |

Ninguno de los dos primeros es el pipeline recomendado. El actual es
[data](data.md) → [trufor](trufor.md) → [training](training.md) →
[evaluation](evaluation.md).

## 1. TruFor solo (`testing`)

La rama `testing` documenta el detector de la primera etapa: una pasada de TruFor
sobre una imagen, sin clasificador entrenado.

Flujo:

```text
imagen
  │  src/detect.py
  ▼
TruFor (congelado)
  ▼
score + mapa + confianza
  ▼
veredicto con umbral 0.5 + visualización
```

Scripts asociados:

| Script | Qué hace |
|---|---|
| `scripts/make_pruebas.py` | genera casos sintéticos con ground-truth: copy-move, splicing, control y splicing JPEG 70 |
| `scripts/preproc_test.py` | barre combinaciones de filtros antes de TruFor y evalúa con 5-fold CV |
| `src/detect.py` | inferencia TruFor-only |

Resultados documentados:

- [E0 — TruFor solo](../experiments/E0-trufor-baseline.md): las muestras oficiales
  dan ~0.19 / ~0.20 para auténticas y ~0.996 / ~0.998 para manipuladas. Los casos
  sintéticos dan 0.999 (copy-move), 0.998 (splicing), 0.200 (control) y 0.926
  (splicing re-guardado en JPEG 70).
- [E1 — Barrido de preprocesamiento](../experiments/E1-preproc-sweep.md): sobre 21
  imágenes propias, `log05` con umbral 0.1315 dio balanced accuracy 0.764 contra
  0.718 de `raw`. La diferencia es de una imagen: es exploratorio.

**Qué no está en `main`**: `scripts/preproc_test.py` y la variante `log05`. Si se
quiere reproducir E1, hay que portarlos.

## 2. ViT desde cero + prior residual (`main`, control)

Fue el primer clasificador. Entraba a un ViT chico con 5 canales (RGB + mapa +
confianza), sumaba el score de TruFor como token y usaba:

```text
logit_final = vit_logit + alpha · logit(score_TruFor)
```

El problema: con ~1000 imágenes únicas, el modelo encontró una salida trivial.
Dejó la rama propia en cero y se limitó a calibrar el score de TruFor:

- `alpha ≈ 1`;
- Spearman **−0.96** contra el score de TruFor;
- AUC **idéntico al baseline**.

Eso está documentado en [E2](../experiments/E2-vit-scratch.md). La loss auxiliar
de [E3](../experiments/E3-aux-loss.md) fue el primer remedio; el rediseño con
backbone preentrenado ([E4](../experiments/E4-swin-coco.md)) fue el segundo.

El código sigue disponible como control:

```bash
python src/train.py ... --backbone scratch --drop 0.15 --out runs/scratch
```

No es el camino recomendado: sirve para comparar “desde cero” contra “features
preentrenados”. Las figuras viejas están en
[`docs/results/`](../results/README.md) y no tienen metadatos de la corrida.

## 3. Runner local con InpaintCOCO (`local`)

La rama `local` intentó correr todo el pipeline en una GPU propia, sin Colab, con
InpaintCOCO como único dataset. El runner `scripts/train_local.py` ejecuta:

```text
prepare → extract → pack → smoke → train → curves → diagnose → eval
```

Características:

- descarga `phiyodr/InpaintCOCO` desde HuggingFace;
- escribe PNG sin recomprimir;
- arma un manifest 1:1 por escena (`coco_<id>`);
- permite `--variant log05` y `--predict <carpeta>`;
- incluye un paso `diagnose` que compara la rama propia contra TruFor.

También dejó los umbrales calibrados de E1 en `src/detect.py`:

```text
log05: 0.1315
raw:   0.3525
```

**No hay métricas conservadas** de esta corrida. Además, la rama quedó a mitad de
camino: su README describe ViT + IMD2020, pero `train_local.py` usa InpaintCOCO y
el ViT desde cero. No tiene `src/backbone.py`, `merge_manifests.py` ni
`prepare_coco_inpaint.py`. El detalle está en
[E5](../experiments/E5-local-inpaintcoco.md).

## Qué no confundir

| Si ves... | No es... |
|---|---|
| `detect.py` con score y mapa | el sistema completo; es TruFor solo |
| `--backbone scratch` | el pipeline actual; es un control |
| `log05` en la rama `local` | una variante disponible en `main` |
| `train_local.py` | el runner de Colab; es una rama vieja con InpaintCOCO |
| `docs/results/vit_scratch_*.png` | evidencia cuantitativa; no tienen metadatos |
| umbral 0.5 en `detect.py` | el umbral calibrado del clasificador |

## Qué rescatar de las ramas viejas

Prioridad sugerida:

1. **`log05` + `preproc_test.py`**: permiten reproducir E1 y comparar variantes
   con la API actual. Habría que adaptarlos a `src/preprocess.py` y
   `src/detect.py` de `main`.
2. **`THRESHOLDS` de `local`**: si se adopta `log05`, el umbral 0.1315 tiene que
   viajar con la variante.
3. **`train_local.py`**: solo si se quiere un runner fuera de Colab. Habría que
   adaptarlo al backbone preentrenado y al manifest multi-dataset.
4. **README de `testing`**: ya está resumido en E0; no hace falta moverlo entero.

Lo que **no** conviene rescatar:

- el ViT desde cero como default (quedó como control);
- el README de `local` mezclando ViT + IMD2020 con InpaintCOCO;
- las figuras sin metadatos como si fueran resultados.

## Enlaces

- [E0 — TruFor solo](../experiments/E0-trufor-baseline.md)
- [E1 — Barrido de preprocesamiento](../experiments/E1-preproc-sweep.md)
- [E2 — ViT desde cero](../experiments/E2-vit-scratch.md)
- [E3 — Loss auxiliar](../experiments/E3-aux-loss.md)
- [E5 — Pipeline local con InpaintCOCO](../experiments/E5-local-inpaintcoco.md)
- [Estado de las ramas](../experiments/README.md)
- [Glosario de términos](../glossary.md)
