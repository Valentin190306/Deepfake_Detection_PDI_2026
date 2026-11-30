# Pipeline del sistema

Esta es la guía del pipeline **actual** (`main`). La idea es que se pueda leer de
arriba abajo, sin saltar entre secciones del README.

Para decisiones, evidencia y experimentos, ver
[`docs/experiments/`](../experiments/resumen.md). Para los flujos viejos, ver
[`legacy.md`](legacy.md).

## Qué pipeline usar

| Quiero... | Ir a |
|---|---|
| Entender el flujo completo | esta página |
| Ver un diagrama de conjunto | [diagram.md](diagram.md) |
| Ver el diagrama de inferencia | [inference.md#diagrama-del-flujo-de-inferencia](inference.md#diagrama-del-flujo-de-inferencia) |
| Preparar los datasets | [data.md](data.md) |
| Extraer mapas de TruFor | [trufor.md](trufor.md) |
| Entrenar el clasificador | [training.md](training.md) |
| Medir un checkpoint | [evaluation.md](evaluation.md) |
| Probar una imagen | [inference.md](inference.md) |
| Correr todo en Colab | [colab.md](colab.md) |
| Entender las ramas viejas | [legacy.md](legacy.md) |

## El pipeline en una frase

Las imágenes se preparan en manifests, TruFor genera mapas, los mapas se
empaquetan en un memmap, y un clasificador aprende a combinarlos para decidir si
una imagen está manipulada.

```text
datos crudos
   │  prepare_*.py
   ▼
manifest.csv
   │  extract_maps.py  (preprocess → TruFor → maps)
   ▼
cache/<variante>__s<S>__ms<max>/*.npz
   │  pack_cache.py
   ▼
packed/<dataset>__s<S>.npy + .json
   │  merge_manifests.py
   ▼
data/manifest_all.csv
   │  train.py  (split por grupo → clasificador)
   ▼
runs/<run>/best.pt + log.csv + config.json
   │  eval.py
   ▼
runs/<run>/eval/metrics.json + predictions.csv + figuras
```

## Pasos

| # | Paso | Página | Script | Entrada | Salida |
|---|---|---|---|---|---|
| 1 | Preparar datasets | [data.md](data.md) | `prepare_imd2020.py`, `prepare_coco_inpaint.py` | Kaggle / HuggingFace | `data/*/manifest.csv` |
| 2 | Extraer mapas | [trufor.md](trufor.md) | `extract_maps.py` | manifest | `cache/.../*.npz` |
| 3 | Empaquetar | [trufor.md](trufor.md) | `pack_cache.py` | cache | `packed/*.npy` + `.json` |
| 4 | Mezclar datasets | [data.md](data.md) | `merge_manifests.py` | manifests + packed | `data/manifest_all.csv` |
| 5 | Entrenar | [training.md](training.md) | `train.py` | manifest + packed | `runs/<run>/` |
| 6 | Evaluar | [evaluation.md](evaluation.md) | `eval.py` | checkpoint + manifest | `runs/<run>/eval/` |
| 7 | Predecir | [inferencia](inference.md) | `predict.py` (pipeline completo), `detect.py` (TruFor solo) o `app.py` (demo) | imagen(es) | probabilidad + veredicto / figuras |

Las páginas de `docs/` agrupan estos pasos en cinco etapas: **datos** cubre los
pasos 1 y 4, **TruFor y cache** los pasos 2 y 3, y entrenamiento, evaluación e
inferencia son los pasos 5, 6 y 7.

En el paso 2, los mapas de TruFor se normalizan a `S×S` con **squash** (se
estiran, sin padding ni crop) antes de guardarse en el cache. El detalle está en
[trufor.md](trufor.md), sección “Normalización de los mapas”.

## Camino rápido

Comandos del flujo completo, con los paths del README. Los placeholders están
marcados con `<...>`.

```bash
# 1. Datos
python src/prepare_imd2020.py --src <carpeta_kaggle> --out data --prefix imd_ \
    --group-by content --pairs balanced
python src/prepare_coco_inpaint.py --out data/coco_inpaint

# 2. Mapas de TruFor
python src/extract_maps.py --manifest data/manifest.csv \
    --cache cache --variants raw --map-size 384 --max-side 1280
python src/extract_maps.py --manifest data/coco_inpaint/manifest.csv \
    --cache cache/coco --variants raw --map-size 384 --max-side 1280

# 3. Empaquetado
python src/pack_cache.py --cache cache/raw__s384__ms1280 --out packed/imd__s384
python src/pack_cache.py --cache cache/coco/raw__s384__ms1280 --out packed/coco__s384

# 4. Manifest mezclado
python src/merge_manifests.py --out data/manifest_all.csv \
    --input imd  data/manifest.csv              packed/imd__s384 \
    --input coco data/coco_inpaint/manifest.csv packed/coco__s384

# 5. Entrenamiento
python src/train.py --manifest data/manifest_all.csv --backbone swin_t \
    --ft partial --size 384 --out runs/swin_partial

# 6. Evaluación
python src/eval.py --manifest data/manifest_all.csv \
    --ckpt runs/swin_partial/best.pt --out runs/swin_partial/eval \
    --split val --by-dataset --bootstrap 500
```

`--max-side 1280` es un límite de memoria para la T4; si tu GPU tiene menos
memoria, bajalo. Se pasa también en COCOInpaint para que la clave del cache
coincida con la del notebook; como ya viene a 512×512, el límite no cambia nada.

## Mapa de artefactos

```text
data/
  manifest.csv                  # IMD2020
  coco_inpaint/manifest.csv     # COCOInpaint
  manifest_all.csv              # mezcla (rutas absolutas + columna packed)
cache/
  raw__s384__ms1280/
    _meta.json
    <stem>.npz
  coco/raw__s384__ms1280/
    _meta.json
    <stem>.npz
packed/
  imd__s384.npy
  imd__s384.json
  coco__s384.npy
  coco__s384.json
runs/
  splits.json
  swin_partial/
    config.json
    log.csv
    best.pt
    last.pt
    eval/
      metrics.json
      predictions.csv
      metricas.png
      galeria.png
```

## Glosario del proyecto (resumen)

> Definiciones completas de ML y del proyecto: [glosario](../glossary.md).

- **manifest**: CSV con `file`, `mask`, `label`, `group`, `source`, `width`,
  `height`. El merged agrega `dataset` y `packed`.
- **variante**: preprocesamiento antes de TruFor (`raw`, `jpeg70`, `jpeg90`,
  `blur1`, `resize1280`, `resize1024+jpeg70`).
- **cache key**: `<variante>__s<S>__ms<max>`. Si `max=0`, no lleva `__ms`.
- **packed**: `.npy` memmap `(N, 5, S, S)` + `.json` con stems, scores y metadata.
- **split**: asignación reproducible de grupos a train/val, guardada en
  `runs/splits.json`.
- **run**: carpeta con `config.json`, `log.csv`, `best.pt`, `last.pt`.
- **umbral**: `thr` (balanced accuracy) y `thr_f1` (F1) guardados en el
  checkpoint.

## Reglas de oro

1. Un cache por dataset: no mezclar claves en el mismo directorio.
2. `--size` tiene que coincidir con el cache empaquetado y con el backbone.
3. Al cambiar grupos, `--pairs` o datasets, borrar `runs/splits.json`.
4. No aplicar aumentos fotométricos después de TruFor: desincronizan los mapas.
5. IMD2020 está inflado porque es el set de entrenamiento de TruFor. El número
   honesto es COCOInpaint o un test externo.
6. La validación se deduplica por foto; el train conserva las repeticiones de
   `--pairs balanced` a propósito.
