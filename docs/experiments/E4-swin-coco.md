# E4 — Swin-T preentrenado + COCOInpaint + `linear/partial/full`

| Campo | Valor |
|---|---|
| **Estado** | Código completo, sin runs conservados |
| **Fecha** | 15–16 de noviembre de 2026 (commits) |
| **Commit / rama** | `ee3c8ff` (rediseño); `f5cdbcd` (limpieza); `main` |
| **Evidencia** | [`docs/pipeline/training.md`](../pipeline/training.md) y [`evaluation.md`](../pipeline/evaluation.md); `src/backbone.py`, `src/model.py`, `src/train.py`, `src/eval.py` |
| **Datos** | IMD2020 + COCOInpaint (manifest mezclado) |
| **Configuración** | `swin_t` por defecto, 5 canales, `--ft linear/partial/full` |
| **Comando** | Ver “Reproducción” |

## Hipótesis

El ViT desde cero no tenía suficientes datos para aprender features. Un backbone
preentrenado en ImageNet debería aportar una representación general de “cómo es
una foto”, dejando al modelo solo la tarea nueva: aprender qué pinta tiene una
edición. Además, COCOInpaint permitía medir generalización fuera del set de
entrenamiento de TruFor.

## Qué se hizo

Se reemplazó el ViT desde cero por un backbone de `timm` con el stem inflado de
3 a 5 canales: RGB + mapa de manipulación + confianza. Los pesos RGB se copian y
los dos canales nuevos arrancan en cero.

Backbones disponibles:

| `--backbone` | Modelo de timm | Params | Rol |
|---|---|---|---:|
| `swin_t` | `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k` | 28M | Default, jerárquico y local |
| `vit_s16` | `vit_small_patch16_384.augreg_in21k_ft_in1k` | 22M | Control de arquitectura |
| `vit_b16` | `vit_base_patch16_384.augreg_in21k_ft_in1k` | 86M | Si el dataset crece |
| `convnext_t` | `convnext_tiny.in12k_ft_in1k` | 28M | Control CNN |

Modos de entrenamiento:

| `--ft` | Qué se congela | Qué se entrena | Qué mide |
|---|---|---|---|
| `linear` | todo el backbone | stem, norma final y cabeza | cuánto valen los features preentrenados |
| `partial` | primeras etapas/bloques | últimas etapas/bloques | punto medio |
| `full` | nada | todo, con `--lr-backbone` y decaimiento por capa | fine-tuning real |

También se agregó:

- COCOInpaint como segundo dataset (`prepare_coco_inpaint.py`).
- `merge_manifests.py` para mezclar manifests y elegir el `.npy` por fila.
- Evaluación `--by-dataset` y test cross-dataset con `--dataset` + `--split all`.
- Prior de TruFor + loss auxiliar (E3).

## Resultado

El README muestra un ejemplo de evaluación por dataset:

```text
coco  n=812 pos=406 | bal_acc 0.87 | AUC 0.91 | AP 0.90
imd   n=271 pos=136 | bal_acc 0.95 | AUC 0.97 | AP 0.96
```

**Estas cifras están reportadas en el README, pero no hay `metrics.json`,
`predictions.csv`, `log.csv` ni checkpoint en el repo que las respalde.** No se
sabe qué corrida, seed, split o versión del dataset las generó. Tratarlas como
“reportadas, no reproducibles”.

## Lectura

La lectura metodológica sí es clara:

- **IMD2020** es el set de entrenamiento de TruFor; su métrica está inflada.
- **COCOInpaint** es out-of-domain y es el número que dice si el clasificador
  generaliza.
- `linear` es la corrida más barata y la primera que hay que hacer: si los
  features congelados ya separan, el fine-tuning tiene poco margen.

Pero sin los runs no se puede afirmar cuál de `linear`, `partial` o `full` ganó,
ni cuánto aportó COCOInpaint.

## Límites

- No hay artefactos de entrenamiento ni de evaluación.
- No se registró la comparación `linear` vs `partial` vs `full`.
- No hay resultados de `--channels maps`, `--no-score` ni `--no-residual`.
- No hay repeticiones con distintas seeds.
- No hay test cross-dataset con un conjunto externo real (CASIA, Columbia,
  CoMoFoD, fotos propias).

## Artefactos

Ninguno conservado en el repo. El código está en `main`.

## Reproducción

```bash
# E4a: transfer learning (solo cabeza + stem + norma)
python src/train.py --manifest data/manifest_all.csv --backbone swin_t \
    --ft linear --lr 1e-3 --out runs/swin_linear

# E4b: partial
python src/train.py --manifest data/manifest_all.csv --backbone swin_t \
    --ft partial --out runs/swin_partial

# E4c: fine-tuning completo
python src/train.py --manifest data/manifest_all.csv --backbone swin_t \
    --ft full --out runs/swin_full

# Evaluación por dataset
python src/eval.py --manifest data/manifest_all.csv \
    --ckpt runs/swin_partial/best.pt --out runs/eval \
    --split val --by-dataset --bootstrap 500
```

Requiere haber construido antes `data/manifest_all.csv`, `packed/imd__s384` y
`packed/coco__s384` (ver [`docs/pipeline/data.md`](../pipeline/data.md) y
[`trufor.md`](../pipeline/trufor.md)).
