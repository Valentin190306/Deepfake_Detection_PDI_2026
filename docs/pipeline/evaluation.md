# Etapa 4 — Evaluación

Esta etapa mide un checkpoint sobre la validación, sobre un subconjunto por
dataset o sobre un test externo. Guarda las métricas, las predicciones por
archivo y las figuras.

## Qué hace

```text
manifest + checkpoint
  │  elegir filas            --split val/train/all + --dataset
  │  deduplicar por foto     el manifest pareado repite auténticas
  ▼
modelo (pesos del checkpoint)
  │  predecir probabilidad
  ▼
runs/<run>/eval/
  metrics.json
  predictions.csv
  metricas.png
  galeria.png
```

## Entradas y salidas

| | Qué |
|---|---|
| **Entrada** | `manifest`, `best.pt`, `runs/splits.json` (salvo `--split all`) |
| **Salida** | `metrics.json`, `predictions.csv`, `metricas.png`, `galeria.png` |
| **Umbral** | el guardado en el checkpoint, salvo `--threshold` o `--thr-f1` |

## Comando mínimo

```bash
python src/eval.py --manifest data/manifest_all.csv \
    --ckpt runs/swin_partial/best.pt --out runs/swin_partial/eval \
    --split val --by-dataset --bootstrap 500
```

## Qué filas se evalúan

| Flag | Qué hace |
|---|---|
| `--split val` | validación según `runs/splits.json` (default) |
| `--split train` | train según el split |
| `--split all` | todas las filas del manifest; ignora el split |
| `--dataset coco` | solo filas con `dataset = coco` |
| `--dataset imd,coco` | varios datasets |

`--split all` es el modo para un test externo o cross-dataset. Si el manifest no
trae columna `packed`, hay que pasar `--packed`.

La selección se **deduplica por foto** antes de medir. El manifest pareado repite
la auténtica una vez por variante; sin deduplicar, la misma imagen pesaría varias
veces.

## El umbral

El checkpoint guarda dos umbrales:

- `thr`: el que maximiza **balanced accuracy** en validación. Es el de operación.
- `thr_f1`: el que maximiza **F1**. Se guarda solo para comparar.

```bash
# umbral balanceado guardado (default)
python src/eval.py ... --ckpt runs/swin_partial/best.pt --out runs/eval

# umbral de F1 guardado
python src/eval.py ... --ckpt runs/swin_partial/best.pt --out runs/eval_f1 --thr-f1

# umbral forzado
python src/eval.py ... --ckpt runs/swin_partial/best.pt --out runs/eval_06 --threshold 0.6
```

Con una validación 77% manipulada, el umbral de F1 se corre hacia predecir
positivo y puede marcar casi cualquier foto auténtica como trucada. Por eso el
default es balanced accuracy. El detalle está en
[E8](../experiments/E8-threshold.md).

## Métricas

Dependen del umbral:

| Métrica | Qué mide |
|---|---|
| `acc` | accuracy global |
| `bal_acc` | promedio de recall y especificidad |
| `f1` | F1 de la clase manipulada |
| `recall` / `spec` | sensibilidad / especificidad |
| `tn`, `fp`, `fn`, `tp` | matriz de confusión |

No dependen del umbral:

| Métrica | Qué mide |
|---|---|
| `auc` | ranking global |
| `ap` | precision-recall average |
| `tpr@fpr1/5/10` | cuántas manipuladas se detectan aceptando 1%, 5% o 10% de falsos positivos |

En uso real, “cuántas trucadas detecto si acepto 5% de falsos positivos” suele ser
la pregunta más útil que un umbral único.

## Bootstrap por escena

`--bootstrap N` agrega un IC 95% de AUC y balanced accuracy. Remuestrea
**escenas**, no imágenes: las variantes de una misma foto no son independientes.
Un bootstrap por fila daría intervalos demasiado angostos.

Con 61 escenas en validación el IC es ancho (±0.05 o más). Conviene reportarlo en
vez de dar el número puntual como definitivo.

## Métricas por dataset

Cuando el manifest mezcla datasets, `eval.py` separa las métricas solo si hay más
de un valor en `dataset`, o cuando se pasa `--by-dataset`.

```text
por dataset:
  coco  n= 812 pos= 406 | bal_acc 0.87 | AUC 0.91 | AP 0.90 | ...
  imd   n= 271 pos= 136 | bal_acc 0.95 | AUC 0.97 | AP 0.96 | ...
```

La lectura que importa:

- **IMD2020** es el set de entrenamiento de TruFor: su número está inflado.
- **COCOInpaint** es out-of-domain y es el que dice si el clasificador generaliza.

Las cifras de arriba son un ejemplo que figuraba en el README anterior
(`f5cdbcd`). **No hay `metrics.json` ni `predictions.csv` en el repo que las
respalde**; están reportadas, no son reproducibles. Ver
[E4](../experiments/E4-swin-coco.md).

## Test cross-dataset

```bash
# entrenado con IMD+COCO, medido solo en COCO (ignora el split guardado)
python src/eval.py --manifest data/manifest_all.csv \
    --ckpt runs/swin_partial/best.pt --out runs/eval_coco \
    --split all --dataset coco

# test externo: otro manifest y su propio cache
python src/eval.py --manifest /ruta/externo/manifest.csv --packed packed/ext \
    --ckpt runs/swin_partial/best.pt --out runs/eval_ext --split all
```

Si el nombre de `--dataset` no existe en el manifest, el script falla listando los
valores que sí hay, en vez de evaluar sobre cero filas.

## Qué produce

```text
runs/swin_partial/eval/
  metrics.json          métricas, umbral, matriz, IC, by_dataset
  predictions.csv       file, label, prob, pred, error, dataset
  metricas.png          matriz de confusión + ROC + PR
  galeria.png           original | mapa | confianza | overlay
```

La galería ordena primero los **errores más confiados**. Es la forma más rápida de
ver qué está mirando el modelo.

## Cómo verificar

```bash
python - <<'PY'
import json, pandas as pd
m = json.load(open("runs/swin_partial/eval/metrics.json"))
print({k: m[k] for k in ("n", "pos", "thr", "bal_acc", "auc", "ap")})
print(m.get("by_dataset", {}).keys())
p = pd.read_csv("runs/swin_partial/eval/predictions.csv")
print(p.shape, p.error.mean())
PY
```

Checklist:

```text
[ ] n y pos coinciden con lo esperado para el split
[ ] thr es el que se quería usar
[ ] metrics.json incluye by_dataset si el manifest mezcla datasets
[ ] predictions.csv tiene una fila por foto única
[ ] la galería muestra mapas alineados con la imagen
[ ] el IC por bootstrap está reportado si se usó
```

## Errores comunes

- **“El split no conoce N grupos”**: se está evaluando con `--split val` un
  manifest distinto al del entrenamiento. Usar `--split all` para un test externo.
- **Manifest sin columna `packed`**: pasar `--packed` con el paquete correcto.
- **Tamaño distinto**: el checkpoint espera el `size` con el que se entrenó; el
  paquete tiene que coincidir.
- **Umbral raro**: si se evalúa un dataset con otra prevalencia, el `thr` de
  validación puede no ser el adecuado. Mirar `tpr@fpr` y la matriz.
- **AUC `NaN`**: la selección quedó con una sola clase. Revisar el filtro
  `--dataset` o el split.
- **`--thr-f1` en un checkpoint viejo**: si no existe `thr_f1`, se usa `thr`.

## Decisiones y evidencia

- [E4 — Swin-T + COCOInpaint](../experiments/E4-swin-coco.md): qué se quería medir
  y qué falta.
- [E8 — Umbral por balanced accuracy](../experiments/E8-threshold.md): el caso de
  85% de falsos positivos con F1.
- [Qué falta](../experiments/README.md#qué-falta): seeds, ablaciones y test
  externo.

## Checklist de la etapa

```text
[ ] checkpoint y manifest son de la misma corrida
[ ] split o filtro elegido a propósito
[ ] umbral anotado (balanceado, F1 o forzado)
[ ] métricas por dataset revisadas
[ ] IC por bootstrap reportado
[ ] errores de la galería mirados, no solo el número global
```

---

> Glosario: [AUC, balanced accuracy, bootstrap, umbral](../glossary.md).
