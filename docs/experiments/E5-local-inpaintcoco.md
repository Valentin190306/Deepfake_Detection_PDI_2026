# E5 — Pipeline local solo con InpaintCOCO

| Campo | Valor |
|---|---|
| **Estado** | Reportado, sin métricas |
| **Fecha** | 10 de noviembre de 2026 (commit) |
| **Commit / rama** | `7d98ec7` (“local test + best config”); `local` |
| **Evidencia** | `local:scripts/train_local.py`; `local:README.md` |
| **Datos** | InpaintCOCO: 1260 pares, 512×512 |
| **Configuración** | ViT desde cero, `map-size=384`, `max-side=1000`, variante `raw` o `log05` |
| **Comando** | `python scripts/train_local.py` |

## Hipótesis

Correr todo el pipeline en una GPU propia, sin depender de Colab, usando
InpaintCOCO como único dataset. InpaintCOCO no está en el entrenamiento de
TruFor, así que sus métricas no están infladas por ese lado.

## Qué se hizo

Se agregó `scripts/train_local.py`, un runner que ejecuta el pipeline completo:

```text
prepare → extract → pack → smoke → train → curves → diagnose → eval
```

Detalles:

- Descarga `phiyodr/InpaintCOCO` desde HuggingFace.
- Escribe imágenes y máscaras en PNG, sin recomprimir.
- Arma el manifest 1:1 por escena: una auténtica por cada variante manipulada.
- Usa el grupo `coco_<id>` para que original y editada no se separen entre train
  y validación.
- Permite `--variant log05` y `--predict <carpeta>` para probar imágenes propias.
- Incluye un paso `diagnose` que compara la rama propia del ViT contra el score
  de TruFor (Spearman y AUC).

El commit se llama “local test + best config”, pero **no hay tabla de métricas
en el repo**. La parte de “best config” que sí quedó documentada es la de E1:
`log05` y umbral 0.1315.

## Resultado

No hay resultados de entrenamiento conservados. El script existe, pero no se
guardaron `log.csv`, `metrics.json`, checkpoints ni figuras de esta corrida.

## Lectura

Es un buen punto de partida para correr en GPU propia y para probar imágenes
propias con `--predict`. Sin embargo, quedó en una rama paralela anterior al
rediseño Swin + COCOInpaint: no tiene `src/backbone.py`, no tiene
`merge_manifests.py` y no tiene `prepare_coco_inpaint.py`.

Además hay una inconsistencia: el README de `local` describe **ViT + IMD2020**,
pero `train_local.py` usa **InpaintCOCO**. La documentación de la rama quedó a
mitad de camino entre las dos versiones.

## Límites

- No está fusionada a `main`.
- No hay métricas ni runs.
- Usa el ViT desde cero, no el backbone preentrenado actual.
- El `diagnose` no tiene resultados guardados.
- No hay comparación contra el pipeline de Colab.

## Artefactos

Ninguno conservado en el repo. El script está en `local:scripts/train_local.py`.

## Reproducción

En la rama `local`:

```bash
python scripts/train_local.py
python scripts/train_local.py --variant log05
python scripts/train_local.py --steps train eval --fresh --seed 1
python scripts/train_local.py --predict mis_fotos/
```

Para llevarlo a `main` habría que adaptarlo al backbone preentrenado y al
manifest multi-dataset actual.
