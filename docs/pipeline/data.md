# Etapa 1 — Datos y manifests

Esta etapa convierte los datasets crudos en un `manifest.csv` que el resto del
pipeline entiende. Hay dos datasets: **IMD2020** (manipulación clásica) y
**COCOInpaint** (el dataset `phiyodr/InpaintCOCO`, objetos borrados por
inpainting). Después se pueden mezclar.

## Qué produce

```text
data/
  images/                       # IMD2020 copiado
  masks/
  manifest.csv
  coco_inpaint/
    images/
    masks/
    manifest.csv
  manifest_all.csv              # mezcla opcional
```

## IMD2020

### Descarga

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('saikotahmed/imd2020'))"
```

Si la descarga anónima falla, configurá `KAGGLE_USERNAME` y `KAGGLE_KEY`.

### Preparación

```bash
python src/prepare_imd2020.py --src <carpeta_kaggle> --out data --prefix imd_ \
    --group-by content --pairs balanced
```

Salida:

```text
data/images/imd_<pair_key>.jpg
data/images/imd_<pair_key>__auth.jpg
data/masks/imd_<pair_key>.png
data/manifest.csv
```

Columnas del manifest:

| Columna | Significado |
|---|---|
| `file`, `mask` | rutas relativas a `data/`; `mask` vacía en auténticas |
| `label` | 1 = manipulada, 0 = auténtica |
| `group` | escena; es lo que usa el split |
| `source` | `tampered` / `authentic` |
| `width`, `height` | tamaño original |

### Grupos: `--group-by`

El split es por **escena**, no por archivo. Si el original cae en train y su
versión editada en validación, la métrica mide memorización.

| `--group-by` | Qué hace |
|---|---|
| `content` | compara imágenes con dHash + NCC fuera de la máscara |
| `name` | usa la carpeta o el nombre del archivo |
| `auto` | `content` en layout plano, `name` si hay carpeta por escena |

En el repack de Kaggle, `content` da **1606 grupos** contra **2131** por nombre,
y evita que **186 de 487** imágenes de validación tengan una gemela en train.
El detalle está en [E6](../experiments/E6-content-grouping.md).

### `--pairs`: escenas con las dos clases

El agrupamiento evita fuga, pero no la confusión escena ↔ clase. Si una
manipulada viene de una escena que nunca aparece como auténtica, el modelo puede
aprender el fondo o el encuadre en vez de la edición.

| Modo | Qué deja | Filas | Únicas | `pos_weight` |
|---|---|---:|---:|---:|
| `off` | todo | 2424 | 2424 | 0.21 |
| `unique` | escenas mixtas, una fila por archivo | 1042 | 1042 | 0.34 |
| `balanced` | escenas mixtas, una auténtica por variante | 1552 | 1042 | 1.00 |

`balanced` descarta 1194 escenas solo-manipuladas y 148 solo-auténticas:
**−61% de las manipuladas**. La validación queda con 61 auténticas únicas.
El detalle está en [E7](../experiments/E7-pairs-balanced.md).

> Al cambiar de modo hay que borrar `runs/splits.json`: los grupos cambian y
> `apply_splits` falla si el split no los conoce.

## COCOInpaint

```bash
python src/prepare_coco_inpaint.py --out data/coco_inpaint
```

El dataset [`phiyodr/InpaintCOCO`](https://huggingface.co/datasets/phiyodr/InpaintCOCO)
trae 1260 pares con la auténtica incluida:

| Campo | Qué es |
|---|---|
| `coco_image` | foto original de COCO (512×512) → auténtica |
| `inpaint_image` | la misma foto con un objeto borrado y rellenado → manipulada |
| `mask` | zona rellenada |
| `coco_details.coco_url` | de qué foto de COCO salió; se usa como escena |

Detalles:

- Se guarda en **PNG** sin pérdida.
- La auténtica se escribe una vez por escena, pero se emite **una fila por
  variante manipulada**: el conjunto queda 1:1 y `pos_weight ≈ 1`.
- `group` es el id de la foto de COCO, así que dos inpainting de la misma escena
  no se separan entre train y validación.
- El manifest incluye `dataset = "coco"`.

## Mezclar datasets

Cada dataset tiene su propio `.npy` empaquetado. En vez de fusionar los arrays,
cada fila del manifest merged lleva su base en la columna `packed`.

```bash
python src/merge_manifests.py --out data/manifest_all.csv \
    --input imd  data/manifest.csv              packed/imd__s384 \
    --input coco data/coco_inpaint/manifest.csv packed/coco__s384
```

El script:

- agrega `dataset`;
- prefija `group` con el nombre del conjunto (`imd:...`, `coco:...`);
- convierte `file` y `mask` a rutas absolutas;
- valida que existan el `.npy` y el `.json` de cada `packed` antes de escribir.

Con la mezcla natural quedan ~1524 escenas (264 de IMD2020 y 1260 de
COCOInpaint) y ~4072 filas, 60% COCO / 40% IMD. El split estratifica por
`(dataset, etiqueta)`.

## Cómo verificar

```bash
python - <<'PY'
import pandas as pd
m = pd.read_csv("data/manifest_all.csv")
print(m.groupby(["dataset", "label"]).size())
print("escenas:", m.group.nunique())
print(m.columns.tolist())
PY
```

Checklist:

```text
[ ] data/manifest.csv existe
[ ] data/coco_inpaint/manifest.csv existe
[ ] data/manifest_all.csv tiene columnas dataset y packed
[ ] cada fila apunta a un archivo existente
[ ] los grupos no se repiten entre datasets (prefijo imd:/coco:)
```

## Errores comunes

- **`--group-by name` en el repack de Kaggle**: agrupa al azar y filtra datos.
- **Cambiar `--pairs` sin borrar el split**: `apply_splits` falla con “El split
  no conoce N grupos”.
- **Manifest merged con rutas relativas**: `merge_manifests.py` las vuelve
  absolutas; si movés el repo, regeneralo.
- **Máscaras invertidas**: `prepare_imd2020.py` diagnostica y `--invert` corrige.
- **COCOInpaint con tamaños distintos**: las filas inconsistentes se omiten.

## Enlaces

- [E6 — Agrupamiento por contenido](../experiments/E6-content-grouping.md)
- [E7 — `--pairs balanced`](../experiments/E7-pairs-balanced.md)
- [Glosario de términos](../glossary.md)
- Código: `src/prepare_imd2020.py`, `src/prepare_coco_inpaint.py`,
  `src/merge_manifests.py`
