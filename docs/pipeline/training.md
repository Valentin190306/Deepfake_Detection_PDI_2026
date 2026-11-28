# Etapa 3 — Entrenamiento del clasificador

Esta etapa entrena el clasificador binario que combina la imagen con los mapas de
TruFor. El split es **por escena**, nunca por archivo: si el original cae en train
y su versión editada en validación, la métrica mide memorización.

## Qué hace

```text
data/manifest_all.csv + packed/<dataset>.npy
  │  make_splits()          split por grupo, estratificado por (dataset, etiqueta)
  ▼
runs/splits.json
  │  MapDataset             lee el memmap, normaliza RGB, augment geométrico
  ▼
clasificador               backbone preentrenado (default Swin-T) o ViT desde cero
  │  BCE + loss auxiliar + prior residual de TruFor
  ▼
runs/<run>/
  config.json
  log.csv
  best.pt                  mejor AUC de validación
  last.pt                  última época, reanudable
```

## Entradas y salidas

| | Qué |
|---|---|
| **Entrada** | `manifest` con columna `packed` (merged) o `--packed` |
| **Split** | `runs/splits.json`; se crea si no existe |
| **Salida** | `runs/<run>/config.json`, `log.csv`, `best.pt`, `last.pt` |
| **Checkpoint** | `model`, `cfg`, `epoch`, `metrics`, `thr`, `thr_f1` |

## Comando mínimo

```bash
python src/train.py --manifest data/manifest_all.csv \
    --backbone swin_t --ft partial --size 384 \
    --out runs/swin_partial
```

Si el manifest **no** trae la columna `packed` (dataset único):

```bash
python src/train.py --manifest data/manifest.csv --packed packed/imd__s384 \
    --backbone swin_t --ft partial --size 384 --out runs/imd_swin
```

## El split

`make_splits()` agrupa por `group` y estratifica por `(dataset, etiqueta)`. Un
grupo mixto (original y manipulada fusionados por contenido) cuenta como positivo
para estratificar, así que siempre cae entero del mismo lado.

- `--val-frac` (default `0.25`) solo se usa **al crear** el split.
- Si `runs/splits.json` ya existe, se respeta salvo `--resplit`.
- `apply_splits()` falla si el manifest tiene grupos que el split no conoce. Eso
  es a propósito: evita filtrar datos sin avisar.
- Al cambiar de dataset, de `--pairs` o de agrupamiento, hay que borrar
  `runs/splits.json`.

La validación se **deduplica por foto**. Con `--pairs balanced` el manifest repite
la auténtica una vez por variante; en train eso es el punto (cada escena pesa
igual), pero en validación la misma foto contaría varias veces y torcería el
umbral y las métricas.

## Canales

| `--channels` | Canales | Uso |
|---|---|---|
| `maps+rgb` | 5: R, G, B, mapa, confianza | default |
| `maps` | 2: mapa, confianza | ablación limpia |

Con `maps+rgb`, el RGB se normaliza con media y desvío de ImageNet; los mapas ya
vienen en 0–1 y no se tocan.

Con `--channels maps`, el stem del backbone se inicializa promediando los kernels
RGB. El transfer es más débil pero no nulo. Es la ablación que separa “detecta la
edición” de “detecta la firma del generador”.

## Backbones

| `--backbone` | Modelo de `timm` | Params | Rol |
|---|---|---|---:|
| `swin_t` | `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k` | 28M | default, jerárquico y local |
| `vit_s16` | `vit_small_patch16_384.augreg_in21k_ft_in1k` | 22M | control de arquitectura |
| `vit_b16` | `vit_base_patch16_384.augreg_in21k_ft_in1k` | 86M | si el dataset crece |
| `convnext_t` | `convnext_tiny.in12k_ft_in1k` | 28M | control CNN |
| `scratch` | ViT chico desde cero | ~15M | control histórico |

El stem se “infla” de 3 a 5 canales: se copian los pesos RGB y los dos canales
nuevos arrancan en cero. En la época 0 el backbone es exactamente el preentrenado;
después los canales nuevos aprenden, porque el gradiente es `x·δ` y el mapa no es
cero.

## Cuánto fine-tuning

| `--ft` | Qué se congela | Qué se entrena | Qué mide |
|---|---|---|---|
| `linear` | todo el backbone | stem, norma final y cabeza | cuánto valen los features preentrenados |
| `partial` | primeras etapas/bloques | últimas etapas/bloques | el punto medio |
| `full` | nada | todo, con `--lr-backbone` y decaimiento por capa | fine-tuning real |

`--unfreeze-blocks N` cambia cuántas etapas/bloques se descongelan en `partial`
(0 = automático: 1 etapa, o 4 bloques en un ViT).

El **stem siempre queda entrenable**, incluso en `linear`. Si se congela, los
mapas no pueden entrar al modelo y el experimento mide otra cosa. Por eso
`linear` no es un linear probe puro: es “features congelados + una puerta de
entrada nueva”.

En `linear` el backbone además queda en modo `eval`: con pesos congelados,
`train()` solo activaría dropout y stochastic depth, o sea features que cambian al
azar en cada época.

> El default de `--ft` es `full`. Para transfer learning hay que pasar
> explícitamente `--ft linear`.

## El modelo

```text
logit_final = vit_logit + alpha · logit(score_TruFor)
```

- `vit_logit` es la rama propia, sin el prior.
- `alpha` arranca en 1, así que el prior de TruFor entra con peso completo desde
  el inicio. La cabeza es nueva, así que el modelo arranca cerca del baseline y
  aprende una corrección.
- `--no-score` saca el score global de la entrada, pero deja el residual.
- `--no-residual` elimina el prior; la loss auxiliar deja de aplicar.
- `--aux-weight` (default `0.5`) supervisa también `vit_logit`. Sin esa loss, el
  camino más barato es dejar la rama propia en cero y limitarse a atenuar el score
  de TruFor.

La ablación limpia es `--channels maps --no-score --no-residual`: el modelo solo
ve los mapas, sin la imagen ni el score.

## Optimización

| Pieza | Default |
|---|---|
| Optimizador | AdamW |
| `--lr` | `3e-4` (cabeza y stem) |
| `--lr-backbone` | `lr/10` si es 0 |
| `--layer-decay` | `0.75` |
| `--wd` | `0.05`, solo en matrices |
| `--warmup` | 10 épocas |
| Scheduler | coseno con `--min-lr 0.01` |
| `--label-smoothing` | `0.05` |
| `--epochs` | 150 |
| `--bs` | 16 |
| `--ema` | `0.999` (0 lo apaga) |
| `--patience` | 20 épocas sin mejorar AUC |
| AMP | fp16 en CUDA, salvo `--no-amp` |

El augment es **solo geométrico**: flips y rot90, aplicados igual a los 5 canales.
Nada fotométrico después de TruFor: desincronizaría los mapas. Para simular
recompresión hay que usar una variante y volver a extraer.

### Épocas, batches y steps

Números redondos solo para el ejemplo; el split real es por grupos, así que la
proporción de imágenes no es exacta.

```text
                       ┌─────────────────────────────────┐
                       │ SPLIT val (256, ejemplo)        │
                       │ solo forward, sin update        │
                       │ → métricas, umbral, best.pt     │
                       └───────────────▲─────────────────┘
                                       │ después de cada época
DATASET (manifest)                     │
│                                      │
└── SPLIT train (768, ejemplo)         │
    │                                  │
    ├── ÉPOCA 1 ───────────────────────┤
    │   ├── batch 1  (16) → step 1     │
    │   ├── batch 2  (16) → step 2     │
    │   ├── ...                        │
    │   └── batch 48 (16) → step 48    │
    │                                  │
    ├── ÉPOCA 2 ───────────────────────┤
    │   └── ...                        │
    │                                  │
    └── ÉPOCA 150 ─────────────────────┘
```

| Término | Qué es | En `train.py` |
|---|---|---|
| **split** | partición train/val/test | `make_splits()`, `--val-frac` |
| **batch** | grupo de imágenes que se procesa junto | `--bs` |
| **step** | un batch: forward + backward | vuelta del `for` sobre `train_dl` |
| **update** | actualización de pesos | `opt.step()`, cada `--grad-accum` steps |
| **época** | una pasada completa por train | `--epochs` |

```text
steps/época   = floor(N_train / B)          # train usa drop_last=True
updates/época = ceil(steps/época / grad_accum)
```

- El train descarta el último batch incompleto (`drop_last=True`); la validación
  lo conserva.
- `--limit-steps` corta el **train** de cada época a N batches para el smoke test;
  la validación se mide completa.
- `--grad-accum` acumula N batches antes de un `opt.step()`. `--limit-steps`
  cuenta batches, no updates.
- El scheduler avanza una vez por época (`sched.step()`), así que `--warmup` y el
  coseno se cuentan en épocas.
- La validación corre después de cada época, solo con forward: no actualiza pesos,
  pero calcula métricas, umbral y `best.pt`.

## Qué produce

```text
runs/
  splits.json
  swin_partial/
    config.json
    log.csv
    best.pt
    last.pt
```

`log.csv` tiene una fila por época:

```text
epoch,lr,train_loss,val_loss,acc,bal_acc,f1,auc,ap,thr,f1_best,secs
```

`best.pt` guarda los pesos de la mejor época por AUC, el umbral balanceado (`thr`)
y el de F1 (`thr_f1`). `last.pt` guarda además optimizador, scheduler, scaler y
EMA para poder reanudar.

## Cómo verificar

Al arrancar, el script imprime:

- filas de train y validación;
- resumen de cada cache (`variant/size`);
- canales, dispositivo y AMP;
- filas por dataset;
- **baseline de TruFor** sobre la misma validación (AUC, AP, F1).

Ese baseline es la referencia: si el clasificador no lo supera, no está aportando.

```bash
# ¿bajó la loss y se guardó el checkpoint?
tail -n 5 runs/swin_partial/log.csv
ls -lh runs/swin_partial/best.pt runs/swin_partial/last.pt
python - <<'PY'
import torch
ck = torch.load("runs/swin_partial/best.pt", map_location="cpu", weights_only=False)
print(ck["epoch"], ck["metrics"], ck["thr"], ck["thr_f1"])
PY
```

Checklist:

```text
[ ] el split tiene train y val con las dos clases
[ ] el tamaño del cache coincide con --size
[ ] el baseline de TruFor quedó impreso
[ ] log.csv tiene una fila por época
[ ] best.pt existe y su AUC es mayor que el baseline
[ ] config.json refleja los flags usados
```

## Errores comunes

- **“El cache está empaquetado a Npx pero --size es M”**: regenerar el paquete o
  pasar el `--size` correcto.
- **“El split no conoce N grupos”**: cambiar el manifest, `--pairs` o el
  agrupamiento invalida el split. Borrar `runs/splits.json` y volver a entrenar.
- **Validación con una sola clase**: AUC y AP quedan en `NaN` y `best.pt` no se
  guarda. Revisar el split o el manifest.
- **Reanudar con flags distintos**: el script avisa si cambió `backbone`, `ft`,
  `aux_weight`, `no_score`, `no_residual`, `channels` o `size`. Para comparar de
  cero, usar `--fresh` o un `--out` nuevo.
- **OOM**: bajar `--bs`, `--size` o `--workers`; el cache ya está en disco.
- **`--ft linear` y `--lr` bajo**: conviene `--lr 1e-3`, porque solo se entrena la
  cabeza.

## Decisiones y evidencia

- [E2 — ViT desde cero](../experiments/E2-vit-scratch.md): por qué el prior
  residual solo llevó a calibrar TruFor.
- [E3 — Loss auxiliar](../experiments/E3-aux-loss.md): qué agrega y qué falta
  medir.
- [E4 — Swin-T + COCOInpaint](../experiments/E4-swin-coco.md): diseño actual y
  estado de las corridas.
- [E7 — `--pairs balanced`](../experiments/E7-pairs-balanced.md): qué se gana y
  qué se pierde al recortar el manifest.
- [E8 — Umbral](../experiments/E8-threshold.md): por qué el checkpoint guarda dos
  umbrales.
- [E9 — Pendientes](../experiments/E9-pendientes.md): ablaciones que faltan.

## Checklist de la etapa

```text
[ ] manifest y packed verificados
[ ] split generado o reutilizado a propósito
[ ] corrida smoke con --limit-steps antes de la corrida larga
[ ] baseline de TruFor anotado
[ ] log.csv y best.pt guardados
[ ] seed y comando anotados para poder repetir
```

---

> Glosario: [loss, logit, prior, residual, fine-tuning](../glossary.md).
