# Sistema de detección de alteraciones en imágenes

Procesamiento Digital de Imágenes (11804) - Universidad Nacional de Luján - 2026, 2do cuatrimestre

Integrantes: Thiago Puyelli, Matias Herrneder, Valentín J. Romero Monteagudo
Profesora: Lic. Sandra Serafino

Detección de **manipulación clásica de imágenes** (splicing, copy-move, eliminación
de objetos por inpainting). El sistema combina dos modelos:

1. **TruFor** (Guillaro et al., CVPR 2023, GRIP-UNINA), preentrenado y **congelado**.
   Por cada imagen devuelve un *score* global, un **mapa de manipulación** y un
   **mapa de confianza**.
2. Un **clasificador con backbone preentrenado** (Swin-T de `timm`, con el stem
   inflado a 5 canales) que recibe la imagen junto con los dos mapas de TruFor y
   devuelve la probabilidad de que la imagen esté manipulada. Se compara
   transfer learning (`--ft linear`) contra fine-tuning (`--ft partial/full`), y
   el ViT desde cero de la primera versión queda como control.

El entrenamiento se hace sobre **IMD2020** (Kaggle: `saikotahmed/imd2020`) más
**COCOInpaint** (dataset `phiyodr/InpaintCOCO`) como segundo conjunto, y está
pensado para correr en una **GPU T4 de Google Colab**.

```text
imagen (tamaño variable)
   │  src/preprocess.py      variantes ANTES de TruFor (raw, jpeg70, blur1, ...)
   ▼
TruFor (congelado)  ──►  score + mapa + confianza  (resolución nativa)
   │  src/maps.py           NORMALIZACIÓN DE TAMAÑO: S×S + uint8
   ▼
cache  ──►  src/pack_cache.py  ──►  memmap local (N, 5, S, S) por dataset
   │  src/merge_manifests.py  une los manifests y marca la base de cada fila
   ▼
Swin-T preentrenado, stem 3→5 (RGB + mapa + confianza)  ──►  P(manipulada)
```

> **Documentación detallada:** [índice de `docs/`](docs/README.md) ·
> [pipeline etapa por etapa](docs/pipeline/README.md) ·
> [glosario de términos](docs/glossary.md) ·
> [registro de experimentos](docs/experiments/README.md).

---

## 1. Requisitos

- **Git**, **curl** y **unzip**
- **uv** (gestor de entornos y paquetes de Python): <https://docs.astral.sh/uv/getting-started/installation/>
- GPU NVIDIA opcional para desarrollo. El entrenamiento serio va en Colab (T4).
- **Python 3.12**

## 2. Instalación

Todos los comandos se ejecutan **desde la raíz del repositorio**.

```bash
git clone https://github.com/Valentin190306/Deepfake_Detection_PDI_2026.git
cd Deepfake_Detection_PDI_2026

uv venv --python 3.12
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 2.1 PyTorch (elegir UNA opción según el hardware)

**Sin GPU (solo CPU, versión liviana):**

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Con GPU NVIDIA:** tomar el comando exacto del selector de
<https://pytorch.org/get-started/locally/> y anteponerle `uv`:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuXXX>
```

> En **Colab no se reinstala torch**: ya viene con CUDA y reinstalarlo suele romper la GPU.

### 2.2 Resto de dependencias

```bash
uv pip install -r requirements.txt
```

`timm` queda fijo en **1.0.30** porque lo usan las dos partes:

- **TruFor** importa `timm.models.layers` (`DropPath`, `to_2tuple`,
  `trunc_normal_`). En 1.x ese módulo sigue existiendo como alias deprecado de
  `timm.layers`, así que la carga del modelo funciona igual (avisa un
  `FutureWarning`, inofensivo).
- **El clasificador** crea los backbones preentrenados (`swin_t`, `vit_s16`, …).
  Los pesos viven en HuggingFace y timm 0.9.16 no los puede bajar con
  `huggingface_hub` 2.x (falla con `ImportError:
  repo_type_and_id_from_hf_id`), que es lo que trae Colab hoy.

`datasets` es para bajar COCOInpaint (ver
[datos](docs/pipeline/data.md#cocoinpaint)); `kagglehub`, para IMD2020; `gradio`,
para la demo web (`src/app.py`).

### 2.3 Bajar TruFor

El código de inferencia y los pesos (~270 MB) **no están en el repositorio**:

```bash
bash scripts/get_trufor.sh
```

Hace un *sparse checkout* de <https://github.com/grip-unina/TruFor> (solo
`test_docker/`, el paquete de inferencia autocontenido) y baja los pesos oficiales.
Es idempotente.

### 2.4 Verificar

```bash
python src/detect.py third_party/trufor/images/
```

Esperado: ~`0.20` para las *pristine* y ~`0.99` para las *tampered*.

---

## 3. Pipeline

El flujo tiene cinco etapas conceptuales y siete pasos. Cada etapa tiene su
página con entradas, salidas, comandos, verificación y errores comunes.

| # | Paso | Página | Script |
|---|---|---|---|
| 1 | Preparar datasets | [datos](docs/pipeline/data.md) | `prepare_imd2020.py`, `prepare_coco_inpaint.py` |
| 2 | Extraer mapas de TruFor | [TruFor y cache](docs/pipeline/trufor.md) | `extract_maps.py` |
| 3 | Empaquetar | [TruFor y cache](docs/pipeline/trufor.md) | `pack_cache.py` |
| 4 | Mezclar datasets | [datos](docs/pipeline/data.md) | `merge_manifests.py` |
| 5 | Entrenar | [entrenamiento](docs/pipeline/training.md) | `train.py` |
| 6 | Evaluar | [evaluación](docs/pipeline/evaluation.md) | `eval.py` |
| 7 | Predecir | [inferencia](docs/pipeline/inference.md) | `predict.py` (pipeline completo), `detect.py` (TruFor solo) o `app.py` (demo) |

### 3.1 Camino rápido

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

# 3. Paquetes (uno por dataset)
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

# 7. Predicción sobre imágenes propias
python src/predict.py mis_fotos/ --ckpt runs/swin_partial/best.pt \
    --cache-meta cache/raw__s384__ms1280/_meta.json --viz
```

`--max-side 1280` es un límite de memoria para la T4; si tu GPU tiene menos
memoria, bajalo. Se pasa también en COCOInpaint para que la clave del cache
coincida con la del notebook; como ya viene a 512×512, el límite no cambia nada.

### 3.2 Qué hay en cada página

| Página | Contenido |
|---|---|
| [datos](docs/pipeline/data.md) | IMD2020, COCOInpaint, manifests, grupos, `--pairs`, merge |
| [TruFor y cache](docs/pipeline/trufor.md) | variantes, TruFor, normalización, `.npz`, `.npy` |
| [entrenamiento](docs/pipeline/training.md) | split, canales, backbones, `--ft`, loss, optimización |
| [evaluación](docs/pipeline/evaluation.md) | umbral, métricas, bootstrap, por dataset, cross-dataset |
| [inferencia](docs/pipeline/inference.md) | `predict.py` (pipeline completo), `detect.py` (TruFor) y `app.py` (demo web) |
| [Colab](docs/pipeline/colab.md) | orden de celdas, variables, reanudación, tiempos |
| [históricos](docs/pipeline/legacy.md) | TruFor-only, ViT desde cero, runner local |
| [glosario](docs/glossary.md) | loss, logit, prior, residual, AUC, balanced accuracy y el vocabulario del proyecto |

### 3.3 Reglas de oro

1. **Un cache por dataset**: no mezclar claves en el mismo directorio.
2. **`--size` tiene que coincidir** con el cache empaquetado y con el backbone.
3. **Al cambiar grupos, `--pairs` o datasets, borrar `runs/splits.json`**.
4. **No aplicar aumentos fotométricos después de TruFor**: desincronizan los mapas.
5. **IMD2020 está inflado** porque es el set de entrenamiento de TruFor. El número
   honesto es COCOInpaint o un test externo.

Los directorios `data/`, `cache/`, `packed/`, `runs/` y `third_party/` están en
`.gitignore`: no se versionan.

---

## 4. Advertencias metodológicas

1. **TruFor se entrenó con IMD2020.** Las métricas sobre ese dataset están
   infladas: el modelo ya vio esas imágenes. El número honesto es el de un test
   externo (COCOInpaint, CASIA, Columbia, CoMoFoD, fotos propias). Por eso el
   flujo mezcla datasets y `eval.py --by-dataset` reporta COCO por separado.
2. **Fuga original/manipulada.** Resuelta con el split por grupo y el
   agrupamiento por contenido (NCC fuera de la máscara); si agregás datos,
   regenerá el split (`--resplit`). Queda un resto inevitable: **148 de las 414
   auténticas** del repack de Kaggle no tienen ninguna manipulada relacionada,
   así que no hay nada que agrupar. Tampoco hay metadatos EXIF (el repack los
   borró), que habrían dado el emparejamiento exacto.
3. **El repack de Kaggle está desordenado.** Nombres tipo identificador sin
   relación con la escena, 45 pares de archivos duplicados literalmente y hasta
   17 versiones de una misma foto bajo ids distintos. Si aparece un release
   mejor, `prepare_imd2020.py` lo acepta igual: el agrupamiento por contenido no
   depende de los nombres.
4. **Desbalance 5:1** en el manifest completo de IMD2020. Con `--pairs balanced`
   queda 1:1 (776 auténticas y 776 manipuladas; 1552 filas, 1042 imágenes
   únicas), a costa de usar 264 escenas. Con la mezcla natural de los dos
   datasets el conjunto queda ~60% COCO / 40% IMD y ~1:1 por escena. En todos los
   casos reportar balanced accuracy, F1, AUC y AP.
5. **COCOInpaint mide "pasó por un generador", no sólo "esta zona se rellenó".**
   Las manipuladas las produjo un modelo de inpainting, mientras que las
   auténticas son fotos de COCO sin pasar por él. Un clasificador puede aprender
   la firma del generador en vez de la edición: si el AUC en COCO es muy alto y en
   IMD2020 no, sospechá de eso. La ablación limpia es
   `--channels maps --no-score --no-residual`: ahí el modelo sólo ve los mapas de
   TruFor, no la imagen que delata al generador.
6. **`--ft linear` no es un linear probe puro.** El stem queda entrenable en todos
   los modos (si se congela, los mapas no entran al modelo). Entrena ~12.4k params
   en Swin-T (stem 7.776 + norma 1.536 + cabeza y proyección 3.074), así que mide
   "features congelados + una puerta de entrada nueva". Para un linear probe de
   verdad habría que descartar los mapas y usar `--channels` RGB puro, que no está
   implementado.
7. **ViT desde cero con ~1000–2400 imágenes** fue el punto más débil del primer
   diseño. El prior + logit residual buscaban no arrancar peor que TruFor,
   pero también ofrecían una salida trivial: copiar el score. En el primer run el
   ViT quedó con **Spearman −0.96** contra el prior y AUC idéntico al baseline;
   la loss auxiliar (`--aux-weight`) es el remedio, y la ablación
   `--no-score --no-residual` dice si los mapas alcanzan por sí solos. Por eso el
   default ahora es un backbone preentrenado y `--backbone scratch` quedó como
   control.
8. **El backbone se crea a `--size`, no a la resolución de ImageNet.** Swin-T se
   preentrena a `224` y ViT-S a `384`; al crearlo a `384` se interpola la
   embedding posicional. Es una decisión consciente del proyecto (los mapas se
   normalizan a `384`), no un error, pero `--size` tiene que coincidir con el
   cache empaquetado y no se cambia sin regenerar el cache.
9. **TruFor es de uso no comercial.** Hay que citar a los autores si se publican
   resultados (Guillaro et al., *TruFor: Leveraging all-round clues for trustworthy
   image forgery detection and localization*, CVPR 2023).

---

## 5. Estructura del repositorio

```text
src/
  detect.py              carga de TruFor y analyze(); lo reutilizan extract_maps y predict
  preprocess.py          variantes de preprocesamiento ANTES de TruFor
  maps.py                normalización de tamaño de los mapas DESPUÉS de TruFor
  prepare_imd2020.py     Kaggle -> images/masks + manifest con grupos
  prepare_coco_inpaint.py  HuggingFace InpaintCOCO -> images/masks + manifest
  extract_maps.py        pasada de TruFor, cache reanudable
  pack_cache.py          .npz -> memmap .npy
  merge_manifests.py     une manifests de varios datasets (columna packed)
  dataset.py             dataset multi-packed, split por grupo, augment
  backbone.py            registry timm, inflado del stem 3->5, modos de congelado
  model.py               clasificador (backbone preentrenado o ViT desde cero)
  train.py               entrenamiento + métricas + checkpoints
  eval.py                evaluación, curvas, métricas por dataset y galería
  predict.py             pipeline completo sobre imágenes propias (CLI)
  app.py                 demo web del mismo pipeline (Gradio)
scripts/
  get_trufor.sh          código + pesos de TruFor
  make_pruebas.py        imágenes de prueba con ground-truth conocido
notebooks/
  train_colab.ipynb      workflow de entrenamiento en Colab (T4)
docs/
  README.md              índice de la documentación
  pipeline/              guía etapa por etapa del flujo actual
  experiments/           fichas E0–E8 y criterio de evidencia
  results/               figuras conservadas
```

---

## 6. Estado de la documentación

- **Pipeline actual**: documentado en [`docs/pipeline/`](docs/pipeline/README.md).
- **Experimentos**: documentados en [`docs/experiments/`](docs/experiments/README.md).
  E0, E1, E6, E7 y E8 tienen números medidos; E2, E3 y E5 están reportados sin
  artefactos; E4 tiene el código completo pero no hay runs conservados. Las
  ablaciones pendientes están en [“Qué falta”](docs/experiments/README.md#qué-falta).
- **Ramas históricas**: `local` y `testing` todavía no están fusionadas. Lo que
  aportan está resumido en [`docs/pipeline/legacy.md`](docs/pipeline/legacy.md).
