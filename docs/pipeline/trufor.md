# Etapa 2 — TruFor, mapas y cache

Esta etapa corre **TruFor una sola vez por imagen** y guarda lo que necesita el
clasificador: el score global, el mapa de manipulación, el mapa de confianza y un
thumbnail RGB. El resultado es un cache reanudable de archivos `.npz`.

TruFor está **congelado**: acá no se entrena nada. Solo se lo usa como extractor
de evidencia.

## Qué hace

```text
imagen
  │  preprocess.apply_variant()      variante opcional ANTES de TruFor
  ▼
TruFor (congelado)
  │  score + mapa + confianza        a resolución nativa
  ▼
maps.normalize_maps()                S×S, uint8
  ▼
cache/<variante>__s<S>__ms<max>/<stem>.npz
```

## Entradas y salidas

| | Qué |
|---|---|
| **Entrada** | `manifest.csv` con `file`, `mask`, `label`, `group` |
| **Salida** | `cache/<clave>/<stem>.npz` + `_meta.json` |
| **Clave del cache** | `<variante>__s<S>__ms<max>` (sin `__ms` si `max=0`) |
| **Contenido del `.npz`** | `map`, `conf`, `score`, `rgb`, `orig_hw` |

## Variantes de preprocesamiento

Se aplican **antes** de TruFor. Si se aplicaran después, el mapa ya no
correspondería a la imagen que ve el clasificador.

| Variante | Qué hace |
|---|---|
| `raw` | identidad |
| `jpeg70` | recompresión JPEG calidad 70 |
| `jpeg90` | recompresión JPEG calidad 90 |
| `blur1` | suavizado gaussiano radio 1.0 |
| `resize1280` | baja el lado mayor a 1280 |
| `resize1024+jpeg70` | resize a 1024 y después JPEG 70 |

Están definidas en `src/preprocess.py`. Para agregar una variante alcanza con
escribir el paso, registrarlo en `STEPS` y declararla en `VARIANTS`.

`--max-side` **no es una variante científica**: es un límite de memoria para la
T4. Se aplica después de la variante y antes de TruFor.

## Normalización de los mapas

TruFor devuelve los mapas a resolución nativa (hasta ~3000×4400 en IMD2020).
Guardarlos así ocuparía decenas de GB y el clasificador necesita una entrada fija.
La normalización se hace una sola vez, inmediatamente después de TruFor.

| Elemento | Política |
|---|---|
| Tamaño | resize “squash” a `S×S`, sin padding |
| Mapa de manipulación | `blend` = `0.5·area + 0.5·max` |
| Confianza | `area` |
| RGB | bilinear con antialias |
| Precisión | `uint8` (1/255 alcanza para probabilidades) |

`area` conserva la forma pero diluye regiones chicas; `max` conserva el pico pero
engorda el área. El promedio conserva las dos cosas.

### Resize “squash”

“Squash” no es un algoritmo de ML: es la política de resize que estira el mapa a
`S×S` sin conservar el aspect ratio, sin padding y sin crop. Si el mapa original
no es cuadrado, la escala horizontal y la vertical son distintas; un círculo
queda como elipse.

```text
mapa nativo H×W (ej. 3000×4400)
        │
        │  squash: se estira a S×S
        │  (sin padding, sin crop)
        ▼
mapa S×S (384×384)  ──►  clasificador
```

No confundir con:

- **letterbox/pad**: conserva el aspect ratio y rellena con ceros;
- **crop**: recorta para conservar el aspect ratio;
- **`--max-side` / `resize1280`**: se aplican **antes** de TruFor, conservan el
  aspecto y solo bajan el lado mayor por memoria (`src/preprocess.py`).

El remuestreo real depende del dato:

| Dato | Remuestreo | Modo default |
|---|---|---|
| Mapa de manipulación | `adaptive_avg_pool2d` / `adaptive_max_pool2d` / mezcla | `blend` = `0.5·area + 0.5·max` |
| Mapa de confianza | `adaptive_avg_pool2d` | `area` |
| RGB | `F.interpolate` bilinear + antialias | — |

Todo termina en `S×S` y se guarda en `uint8`; `orig_hw` queda como metadata. El
clasificador no vuelve a redimensionar: `dataset.py` lee el packed `(N,5,S,S)`
tal cual.

Por qué se eligió:

- el presupuesto de píxeles es `S×S`: padding desperdicia píxeles en los bordes y
  crop pierde contenido; squash usa todos;
- para clasificación (“¿está manipulada?”), la geometría exacta importa menos que
  cubrir toda la imagen;
- RGB y mapas se estiran igual, así que los 5 canales quedan alineados.

Trade-offs: distorsiona el aspect ratio y, con `area`, las regiones chicas se
diluyen. `max` conserva los picos pero engorda las áreas; `blend` compensa. Si la
tarea necesitara localización precisa o features sensibles al aspect ratio,
convendría letterbox o tiling.

## Comandos

```bash
# IMD2020
python src/extract_maps.py --manifest data/manifest.csv \
    --cache cache --variants raw --map-size 384 --max-side 1280

# COCOInpaint (512×512; el límite no lo cambia, pero mantiene la misma clave)
python src/extract_maps.py --manifest data/coco_inpaint/manifest.csv \
    --cache cache/coco --variants raw --map-size 384 --max-side 1280
```

Flags útiles:

| Flag | Para qué |
|---|---|
| `--variants raw jpeg70` | extraer varias variantes en una pasada |
| `--limit 20` | smoke test con las primeras 20 imágenes |
| `--overwrite` | recalcular aunque exista el `.npz` |
| `--heat-mode area/max/blend` | política del mapa |
| `--conf-mode area/max/blend` | política de la confianza |
| `--device cpu/cuda/auto` | forzar dispositivo |

## Empaquetado

Leer miles de `.npz` sueltos en cada época es lento y frágil. `pack_cache.py`
junta un cache en un único memmap:

```bash
python src/pack_cache.py --cache cache/raw__s384__ms1280 --out packed/imd__s384
python src/pack_cache.py --cache cache/coco/raw__s384__ms1280 --out packed/coco__s384
```

Produce:

```text
packed/imd__s384.npy    uint8 (N, 5, S, S)   canales: R, G, B, mapa, confianza
packed/imd__s384.json   stems, scores, orig_hw, size, channels, variante, ...
```

El `.npy` se abre con `mmap_mode="r"`, así que no hace falta cargarlo entero en
RAM. Hay que re-empaquetar si se agregan imágenes o se cambia el cache.

**Un paquete por dataset.** `pack_cache.py` empaqueta todos los `.npz` del
directorio, así que `--cache` tiene que ser el de una sola clave, no la carpeta
padre.

## Qué produce

```text
cache/
  raw__s384__ms1280/
    _meta.json
    imd_0001.npz
    imd_0002.npz
    ...
  coco/
    raw__s384__ms1280/
      _meta.json
      coco_0001.npz
      ...
packed/
  imd__s384.npy
  imd__s384.json
  coco__s384.npy
  coco__s384.json
```

## Cómo verificar

```bash
# ¿están todos los .npz?
ls cache/raw__s384__ms1280/*.npz | wc -l

# ¿qué configuración tiene el cache?
cat cache/raw__s384__ms1280/_meta.json

# ¿el paquete tiene el tamaño esperado?
python - <<'PY'
import json, numpy as np
meta = json.load(open("packed/imd__s384.json"))
arr = np.load("packed/imd__s384.npy", mmap_mode="r")
print(arr.shape, arr.dtype, len(meta["stems"]), meta["variant"], meta["size"])
PY
```

Checklist:

```text
[ ] el manifest tiene N filas
[ ] el cache tiene N imágenes únicas en .npz
[ ] _meta.json coincide con la variante y el tamaño que se van a usar
[ ] packed/<dataset>.npy existe y su primera dimensión es N
[ ] packed/<dataset>.json tiene N stems y N scores
[ ] el tamaño S del paquete coincide con --size del entrenamiento
```

## Errores comunes

- **OOM en la T4**: `extract_maps.py` reintenta la imagen en CPU antes que
  redimensionar. Si se repite, bajá `--max-side`.
- **Cache mezclado**: `pack_cache.py` falla si encuentra `.npz` de distinto
  tamaño. Suele pasar cuando se apuntó `--cache` a la carpeta padre.
- **Cambiar `--map-size` o `--max-side`**: genera otra clave de cache. No se
  reutiliza nada, y el `.npy` viejo no sirve para el nuevo `--size`.
- **Variante desconocida**: el script falla listando las variantes disponibles.
- **`--pairs balanced`**: el manifest repite auténticas, pero `extract_maps.py`
  deduplica por `stem` y corre TruFor una sola vez por foto.
- **Interrupción de Colab**: el cache es reanudable y escribe de forma atómica;
  volver a lanzar el mismo comando saltea lo ya procesado.

## Decisiones y evidencia

- [E0 — TruFor solo y casos sintéticos](../experiments/E0-trufor-baseline.md):
  qué tan bien separa TruFor antes de entrenar nada.
- [E1 — Barrido de preprocesamiento](../experiments/E1-preproc-sweep.md):
  comparación de variantes y por qué `log05` quedó como exploratorio.
- `src/maps.py` documenta la política de normalización.
- `src/extract_maps.py` documenta el contrato del `.npz` y la reanudabilidad.

## Checklist de la etapa

```text
[ ] manifest.csv revisado (grupos y etiquetas)
[ ] variante elegida y justificada
[ ] cache completo, sin errores en el log
[ ] _meta.json coincide con la configuración esperada
[ ] packed/<dataset>.npy + .json generados
[ ] tamaño del paquete anotado para pasarle --size a train.py
```

---

> Glosario: [términos de ML y del proyecto](../glossary.md).
