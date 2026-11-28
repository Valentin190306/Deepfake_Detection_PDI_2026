# Etapa 5 — Inferencia

Hay **dos formas de inferencia** y conviene no confundirlas:

| Forma | Qué corre | Dónde vive |
|---|---|---|
| TruFor solo | score + mapa + confianza | `src/detect.py` |
| Pipeline completo | TruFor → mapas → clasificador | `notebooks/train_colab.ipynb`, sección 10 |

`src/detect.py` **no usa el clasificador entrenado**. Es el detector TruFor de la
primera etapa: sirve para verificar el entorno, generar mapas y tener un baseline.
La decisión del sistema actual la da el clasificador, y esa inferencia todavía no
tiene un script de línea de comandos: está en el notebook.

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
- Es el mismo `analyze()` que usa `extract_maps.py`, así que el score y los mapas
  son consistentes con los del entrenamiento.

## Pipeline completo (notebook)

La última celda de la sección 10 de `notebooks/train_colab.ipynb` hace exactamente
lo mismo que `extract_maps.py`, pero para imágenes sueltas y mostrando el
resultado:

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

Para un lote grande conviene el flujo de evaluación, no el notebook:

1. Armar un `manifest.csv` con `file`, `mask`, `label`, `group`, `source`,
   `width`, `height`.
2. Correr `extract_maps.py` con la misma variante y tamaño del entrenamiento.
3. Empaquetar con `pack_cache.py`.
4. Evaluar con `eval.py --split all --packed <paquete>`.

Eso da `metrics.json`, `predictions.csv` y la galería, y es reproducible. El
notebook sirve para una demo o para pocas imágenes propias.

## Qué produce

```text
runs/deteccion/
  foto1_trufor.png       original | mapa | overlay | confianza
  foto2_trufor.png
  scores.json            solo si se pasó --json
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
```

Esperado en el smoke test: ~`0.19` para las *pristine* y ~`0.99` para las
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

- **Usar `detect.py` como si fuera el sistema completo**: solo corre TruFor.
- **Umbral 0.5 en el clasificador**: el punto de operación es el `thr` guardado
  en `best.pt`.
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
- `src/detect.py` y la sección 10 del notebook son la referencia de código.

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
