# Etapa 5 — Inferencia

Hay **tres formas de inferencia** y conviene no confundirlas:

| Forma | Qué corre | Dónde vive |
|---|---|---|
| TruFor solo | score + mapa + confianza | `src/detect.py` |
| Pipeline completo (CLI) | TruFor → mapas → clasificador | `src/predict.py` |
| Demo web | lo mismo, en el navegador | `src/app.py` |

`src/detect.py` **no usa el clasificador entrenado**. Es el detector TruFor de la
primera etapa: sirve para verificar el entorno, generar mapas y tener un baseline.
La decisión del sistema la da `src/predict.py` (o `src/app.py`), que corren el
pipeline completo sobre imágenes propias. El notebook conserva la misma lógica
para Colab.

## Diagrama del flujo de inferencia

Vista de ejecución de `src/predict.py`: la imagen entra a TruFor, sus mapas y el
RGB se normalizan a `S×S`, y el clasificador produce la probabilidad. Los pasos
internos de cada bloque están en las secciones siguientes.

```mermaid
flowchart TB
    subgraph S1["Carga"]
        direction TB
        C1[("best.pt + _meta.json")]
        C2["load_predictor()"]
        C1 --> C2
    end

    subgraph S2["Preparación"]
        direction TB
        P1["imagen RGB"]
        P2["variante + max_side"]
        P3["TruFor congelado"]
        P1 --> P2 --> P3
    end

    subgraph S3["Evidencia de TruFor"]
        direction TB
        E1["score + mapa + confianza"]
        P3 --> E1
    end

    subgraph S4["Clasificador"]
        direction TB
        M1["mapas + RGB → S×S<br/>5 canales"]
        M2["Swin-T (stem 3→5)"]
        M3["cabeza + prior"]
        M4["probabilidad"]
        M1 --> M2 --> M3 --> M4
    end

    subgraph S5["Salida"]
        direction TB
        O1["prob ≥ thr → veredicto"]
        O2["score ≥ thr_trufor → veredicto TruFor"]
        O3[("PNG / CSV")]
        O1 --> O3
        O2 --> O3
    end

    C2 -.-> P3
    C2 -.-> M2
    P2 -->|"RGB"| M1
    E1 -->|"mapa + conf"| M1
    E1 -->|"score / prior"| M3
    M4 --> O1
    E1 --> O2
```

Fallback en texto:

```text
imagen RGB
   │  variante + max_side
   ▼
TruFor (congelado)
   │  score + mapa + confianza
   ▼
mapas + RGB → S×S  (5 canales)
   │
   ▼
Swin-T (stem 3→5)
   │  + prior del score (si use_score / residual)
   ▼
cabeza → probabilidad
   │
   ├── prob ≥ thr → veredicto del modelo
   └── score ≥ thr_trufor → veredicto TruFor
```

Puntos que el diagrama deja explícitos:

- `load_predictor()` lee la variante, `S`, `max_side`, `heat_mode` y `conf_mode`
  de `_meta.json`, y `thr` / `thr_trufor` del checkpoint.
- TruFor ve el RGB a resolución nativa; Swin ve el RGB reescalado a `S×S` y los
  mapas normalizados.
- El `score` de TruFor entra al clasificador como prior (si `use_score`) y como
  residual (si `residual`).
- La decisión es la del modelo; el veredicto de TruFor se reporta aparte.

## TruFor solo (`src/detect.py`)

```bash
python src/detect.py <imagen|carpeta|glob> \
    --out runs/deteccion --viz --json runs/deteccion/scores.json
```

| Flag | Qué hace |
|---|---|
| `input` | archivo, carpeta recursiva o glob |
| `--out` | carpeta de las visualizaciones (default `runs/deteccion`) |
| `--viz` | guarda un PNG por imagen: original, mapa, overlay y confianza |
| `--json` | guarda todos los scores en un `.json` |
| `--threshold` | umbral de veredicto (default `0.5`) |
| `--device` | `auto`, `cuda` o `cpu` |

Salida por imagen:

```json
{
  "file": "...",
  "score": 0.9979,
  "verdict": "MANIPULADA",
  "size": [alto, ancho],
  "area_sospechosa": 0.03
}
```

`area_sospechosa` es la fracción del área con mapa ≥ 0.5. Sirve para descartar
activaciones dispersas que parecen ruido y no una región editada.

### Qué tener en cuenta

- **No redimensiona**: TruFor trabaja a resolución nativa y redimensionar
  destruiría las huellas de bajo nivel que busca.
- **OOM**: si una imagen grande no entra en la GPU, reintenta en CPU antes que
  redimensionar.
- **El umbral 0.5 es el default de TruFor**, no una calibración del proyecto.
  Sobre imágenes de otra naturaleza el punto de operación puede correrse.
- Es el mismo `analyze()` que usan `extract_maps.py` y `predict.py`, así que el
  score y los mapas son consistentes con los del entrenamiento.

## Pipeline completo (`src/predict.py`)

Es la versión de línea de comandos de la última celda del notebook. Corre
`imagen → variante → TruFor → normalización a S → clasificador` y muestra el
score de TruFor (referencia), la probabilidad del modelo (la decisión, con el
`thr` del checkpoint) y el veredicto.

```bash
python src/predict.py <imagen|carpeta|glob> \
    --ckpt runs/swin_partial/best.pt \
    --cache-meta cache/raw__s384__ms1280/_meta.json \
    --viz --csv runs/prediccion/resultados.csv
```

| Flag | Qué hace |
|---|---|
| `input` | archivo, carpeta recursiva o glob |
| `--ckpt` | checkpoint (`runs/<run>/best.pt`); default `runs/swin_full/best.pt` |
| `--cache-meta` | `_meta.json` del cache con el que se entrenó el checkpoint |
| `--threshold` | umbral del clasificador; por defecto, el `thr` del checkpoint |
| `--trufor-threshold` | umbral del veredicto aparte de TruFor; por defecto, el del checkpoint o `0.5` |
| `--viz` | guarda un PNG por imagen con los mapas |
| `--out` | carpeta de las figuras (default `runs/prediccion`) |
| `--csv` | guarda los resultados en un `.csv` |
| `--device` | `auto`, `cuda` o `cpu` |

**`--cache-meta` es obligatorio en la práctica.** El default del script
(`cache/imd/raw__s384__ms1000/_meta.json`) es solo un ejemplo: hay que apuntarlo
al `_meta.json` del cache real. De ahí se leen variante, `S`, `max_side`,
`heat_mode` y `conf_mode`, para que la entrada sea idéntica a la del
entrenamiento.

Salida por imagen (tabla en la terminal y, si se pide, `.csv`):

| Columna | Qué es |
|---|---|
| `modelo` | probabilidad del clasificador; **es la decisión** |
| `veredicto` | `MANIPULADA` si `modelo >= thr` |
| `TruFor` | score del baseline, como referencia |
| `veredicto` (TruFor) | veredicto con el umbral de TruFor |
| `coinciden` | si los dos veredictos coinciden |

## Demo web (`src/app.py`)

Envuelve el mismo pipeline en una interfaz de Gradio:

```bash
python src/app.py --ckpt runs/swin_partial/best.pt \
    --cache-meta cache/raw__s384__ms1280/_meta.json
```

Abre `http://localhost:7860`. Flags útiles: `--share` (link público temporal),
`--auth` (usuario `demo` y contraseña generada), `--password`, `--port`,
`--host` y `--examples` (carpeta con subcarpetas `autenticas/` y `manipuladas/`).
Requiere `gradio>=6`, que ya está en `requirements.txt`.

## Pipeline completo en el notebook

La última celda de la sección 10 de `notebooks/train_colab.ipynb` hace lo mismo
que `predict.py`, pero dentro de Colab y mostrando el resultado:

```text
imagen
  │  apply_variant(variante)
  │  max_side(max_side_usado)          si el cache se generó con límite
  ▼
TruFor
  │  score, heat, conf
  ▼
normalize_maps(S, heat_mode, conf_mode)
  │  uint8, igual que el cache
  ▼
modelo (best.pt)
  ▼
probabilidad + veredicto con thr del checkpoint
```

Puntos importantes:

- La variante, `S`, `heat_mode`, `conf_mode` y `max_side` se leen del
  `_meta.json` del cache con el que se entrenó. Así la entrada es idéntica a la
  del entrenamiento.
- El tensor pasa por `uint8` antes de entrar al modelo, igual que en
  `pack_cache.py`. No es un detalle cosmético: evita una diferencia de
  cuantización entre train e inferencia.
- El RGB se normaliza con media y desvío de ImageNet; los mapas no se tocan.
- El veredicto usa el `thr` guardado en el checkpoint, no 0.5.

### Cómo leer la salida

| Columna | Qué es |
|---|---|
| `TruFor` | score del baseline, como referencia |
| `modelo` | probabilidad del clasificador; **es la decisión** |
| `veredicto` | `MANIPULADA` si `modelo >= thr` |

Una probabilidad baja **no demuestra** que la foto sea auténtica, ni una alta que
esté manipulada. TruFor se entrenó con IMD2020 y reacciona fuerte a fotos
recomprimidas, capturas de pantalla o con filtros.

## Inferencia sobre muchas imágenes

Para muchas imágenes **sin etiquetas**, `predict.py` acepta una carpeta o un glob
y escribe el CSV:

```bash
python src/predict.py mis_fotos/ --ckpt runs/swin_partial/best.pt \
    --cache-meta cache/raw__s384__ms1280/_meta.json \
    --csv runs/prediccion/resultados.csv
```

Para un lote **etiquetado** conviene el flujo de evaluación, que calcula
métricas y galería:

1. Armar un `manifest.csv` con `file`, `mask`, `label`, `group`, `source`,
   `width`, `height`.
2. Correr `extract_maps.py` con la misma variante y tamaño del entrenamiento.
3. Empaquetar con `pack_cache.py`.
4. Evaluar con `eval.py --split all --packed <paquete>`.

Eso da `metrics.json`, `predictions.csv` y la galería, y es reproducible. El
notebook y la demo sirven para pocas imágenes propias.

## Qué produce

```text
runs/deteccion/          # detect.py
  foto1_trufor.png       original | mapa | overlay | confianza
  foto2_trufor.png
  scores.json            solo si se pasó --json

runs/prediccion/         # predict.py con --viz / --csv
  foto1.png              mapas + veredicto del clasificador
  resultados.csv
```

## Cómo verificar

```bash
# smoke test con las imágenes oficiales de TruFor
python src/detect.py third_party/trufor/images/ --viz

# revisar el JSON
python - <<'PY'
import json
for r in json.load(open("runs/deteccion/scores.json")):
    print(f"{r['score']:.4f}  {r['verdict']:<10}  {r['file']}")
PY

# pipeline completo sobre una carpeta propia
python src/predict.py mis_fotos/ --ckpt runs/swin_partial/best.pt \
    --cache-meta cache/raw__s384__ms1280/_meta.json
```

Esperado en el smoke test: ~`0.20` para las *pristine* y ~`0.99` para las
*tampered*. En GPU los decimales varían un poco.

Checklist:

```text
[ ] las imágenes se leyeron en RGB
[ ] el score y el veredicto son coherentes con el umbral usado
[ ] el mapa señala una región, no ruido disperso
[ ] la variante y el tamaño coinciden con los del entrenamiento
[ ] el umbral es el del checkpoint, no 0.5, para el clasificador
```

## Errores comunes

- **Usar `detect.py` como si fuera el sistema completo**: solo corre TruFor; para
  la decisión del clasificador hay que usar `predict.py` o `app.py`.
- **Umbral 0.5 en el clasificador**: el punto de operación es el `thr` guardado
  en `best.pt`.
- **Olvidar `--cache-meta`**: el default de `predict.py` es solo un ejemplo. Si
  apunta a otro cache, la variante, el tamaño o los modos de mapa no coinciden
  con los del entrenamiento.
- **Cambiar la variante o el `max_side` en inferencia**: la entrada deja de ser
  la del entrenamiento y la probabilidad no es comparable.
- **Pasar el RGB sin normalizar**: el backbone preentrenado espera media y desvío
  de ImageNet.
- **Redimensionar antes de TruFor**: destruye las huellas de bajo nivel. El
  `max_side` es un límite de memoria, no un resize cosmético.
- **Imágenes muy grandes**: puede hacer OOM; `detect.py` reintenta en CPU.

## Decisiones y evidencia

- [E0 — TruFor solo](../experiments/E0-trufor-baseline.md): scores de las muestras
  oficiales y de los casos sintéticos.
- [E1 — Preprocesamiento](../experiments/E1-preproc-sweep.md): por qué la variante
  importa.
- [E8 — Umbral](../experiments/E8-threshold.md): por qué el clasificador no usa
  0.5.
- `src/predict.py` es la referencia de código del pipeline completo; `src/app.py`
  reutiliza su lógica para la demo web. `src/detect.py` y la sección 10 del
  notebook quedan como referencia de TruFor solo y de Colab.

## Checklist de la etapa

```text
[ ] elegir TruFor solo o pipeline completo
[ ] verificar que la configuración de entrada coincide con la del entrenamiento
[ ] usar el umbral correcto
[ ] mirar el mapa, no solo el número
[ ] anotar que una probabilidad no es una prueba legal
```

---

> Glosario: [logit, probabilidad, umbral, score](../glossary.md).
