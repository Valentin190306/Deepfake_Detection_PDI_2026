# Resumen de experimentos

## Índice

| ID | Experimento | Estado | Resultado en una línea |
|---|---|---|---|
| E0 | TruFor solo | Medido | Separa muestras oficiales y sintéticas; JPEG 70 baja el margen |
| E1 | Barrido de preprocesamiento | Medido, frágil | `log05` gana por una imagen sobre 21 |
| E2 | ViT desde cero + prior | Reportado | Colapsa a calibrar el score de TruFor |
| E3 | Loss auxiliar | Reportado | Corrección razonable, insuficiente sola |
| E4 | Swin-T + COCOInpaint | Código completo, sin runs | Diseño actual; métricas viejas sin respaldo |
| E5 | Pipeline local con InpaintCOCO | Reportado, sin métricas | Runner histórico, anterior al rediseño |
| E6 | Agrupamiento por contenido | Medido | Evita fuga real entre train y validación |
| E7 | `--pairs balanced` | Medido | Más limpio, pero deja solo 264 escenas |
| E8 | Umbral balanced accuracy vs F1 | Medido, anecdótico | F1 lleva a 85% de falsos positivos |

## E0 — TruFor solo

**Datos:** 4 muestras oficiales + 4 casos sintéticos

- **Pregunta:** verificar TruFor en el entorno y medir su comportamiento con
  ground truth conocido.
- **Qué se hizo:** se corrieron las 4 imágenes oficiales y 4 casos fabricados con
  PIL: copy-move, splicing, control y el mismo splicing re-guardado en JPEG 70.
- **Resultado:** las pristine dan 0.194 y 0.200; las tampered, 0.996 y 0.998. Los
  sintéticos dan 0.999 (copy-move), 0.998 (splicing), 0.200 (control) y 0.926
  (splicing JPEG 70).
- **Lectura:** TruFor separa bien, pero la recompresión JPEG 70 baja el score de
  0.998 a 0.926. Las huellas de bajo nivel son frágiles. El umbral 0.5 es el
  default de TruFor, no una calibración del proyecto.
- **Evidencia:** `testing:README.md` §2.4 y §5; `scripts/make_pruebas.py`.

## E1 — Barrido de preprocesamiento

**Datos:** 21 imágenes propias (10 auténticas, 11 manipuladas)

- **Pregunta:** ¿algún filtro antes de TruFor realza las huellas de manipulación?
- **Qué se hizo:** se compararon suavizados gaussianos (σ 0.5, 1.0, 2.0), Sobel,
  Laplaciano y la opción sin filtro, con validación cruzada de 5 folds y umbral
  elegido sin mirar la imagen evaluada.
- **Resultado:** ganó `log05` (Gauss σ=0.5 → Laplaciano) con umbral 0.1315 y
  balanced accuracy 0.764; `raw` quedó en 0.718 con umbral 0.3525. La diferencia
  es de una imagen sobre 21.
- **Lectura:** es exploratorio. Alcanzó para dejar `log05` calibrado en `local`,
  pero no para afirmar una mejora general.
- **Evidencia:** `testing:scripts/preproc_test.py`; `local:src/detect.py`;
  `local:README.md` §2.4.

## E2 — ViT desde cero + prior residual

**Datos:** IMD2020 con `--pairs balanced` (~1000 imágenes únicas)

- **Pregunta:** ¿un ViT chico desde cero, con imagen + mapas, supera al score de TruFor?
- **Qué se hizo:** ViT de ~15M params, 5 canales, `dim=384`, `depth=8`, `heads=6`.
  El logit final era `vit_logit + alpha · logit(score_TruFor)`.
- **Resultado:** `alpha ≈ 1` y AUC idéntico a la referencia del TruFor. El modelo
  aprendió a copiar o atenuar el score, no a detectar.
- **Lectura:** el prior residual era una salida trivial. Motivó la loss auxiliar
  (E3) y el backbone preentrenado (E4).
- **Evidencia:** `src/model.py`; figuras en `docs/results/`.

## E3 — Loss auxiliar

**Datos:** IMD2020 con `--pairs balanced`

- **Pregunta:** ¿supervisar `vit_logit` impide que el modelo se limite a atenuar el score?
- **Qué se hizo:** se sumó una loss auxiliar sobre la rama propia, con
  `--aux-weight 0.5` por defecto. `--aux-weight 0` reproduce E2.
- **Resultado:** es una corrección metodológica razonable, pero no alcanza sola:
  con ~1000 imágenes el problema de fondo es la falta de datos y de features
  preentrenados.
- **Lectura:** complementa a E4; no reemplaza el cambio de backbone.
- **Evidencia:** `src/train.py` y `src/model.py`.

## E4 — Swin-T preentrenado + COCOInpaint

**Datos:** IMD2020 + COCOInpaint

- **Pregunta:** ¿un backbone preentrenado y un segundo dataset fuera de dominio
  mejoran la generalización?
- **Qué se hizo:** Swin-T de `timm` con stem 3→5, COCOInpaint como segundo
  dataset, `merge_manifests.py` y evaluación `--by-dataset`. Se comparan
  `--ft linear`, `partial` y `full`.
- **Resultado:** el README anterior (`f5cdbcd`) muestra `coco n=812 ... bal_acc
  0.87 / AUC 0.91 / AP 0.90` e `imd n=271 ... 0.95 / 0.97 / 0.96`.
- **Lectura:** IMD2020 está inflado porque es el train de TruFor; COCOInpaint es
  el número honesto de generalización. `linear` es la corrida más barata y la
  primera que hay que hacer.
- **Evidencia:** `main`; `src/backbone.py`, `src/model.py`, `src/train.py`,
  `src/eval.py`.

## E5 — Pipeline local solo con InpaintCOCO

**Datos:** InpaintCOCO (1260 pares, 512×512)

- **Pregunta:** ¿se puede correr todo el pipeline en una GPU propia, sin Colab?
- **Qué se hizo:** `scripts/train_local.py` ejecuta `prepare → extract → pack →
  smoke → train → curves → diagnose → eval`, con ViT desde cero, `map-size=384`,
  `max-side=1000` y variante `raw` o `log05`.
- **Resultado:** el runner existe, pero no quedaron métricas. Es anterior al
  rediseño Swin + COCOInpaint: no tiene `backbone.py`, `merge_manifests.py` ni
  `prepare_coco_inpaint.py`.
- **Lectura:** sirve como punto de partida para GPU propia y para `--predict`,
  pero es histórico.
- **Evidencia:** `local:scripts/train_local.py`; `local:README.md`.

## E6 — Agrupamiento por contenido

**Datos:** IMD2020 (repack de Kaggle)

- **Pregunta:** ¿cómo definir “escena” si los nombres del repack no son confiables?
- **Qué se hizo:** se comparó agrupar por nombre contra agrupar por contenido
  (dHash + NCC fuera de la máscara, complete-linkage).
- **Resultado:** por contenido quedan 1606 grupos contra 2131 por nombre. Por
  nombre, 186 de 487 imágenes de validación (38%) tienen una gemela en train; por
  contenido, 0 familias partidas. Quedan 148 auténticas sin manipulada
  relacionada. El repack trae 45 pares duplicados literalmente y hasta 17
  versiones de una misma foto bajo ids distintos.
- **Lectura:** agrupar por nombre es casi al azar; el agrupamiento por contenido
  evita fuga real y es la base del split actual.
- **Evidencia:** `src/prepare_imd2020.py`; `docs/pipeline/data.md`.

## E7 — `--pairs balanced` vs manifest completo

**Datos:** IMD2020, escenas con las dos clases

- **Pregunta:** ¿conviene recortar a escenas que tengan auténtica y manipulada?
- **Qué se hizo:** se compararon `--pairs off` (2424 filas, `pos_weight 0.21`),
  `unique` (1042, 0.34) y `balanced` (1552 filas, 1042 imágenes únicas,
  `pos_weight 1.00`).
- **Resultado:** de 1606 escenas, solo 264 tienen las dos clases. `balanced`
  descarta 1194 escenas solo-manipuladas y 148 solo-auténticas: −61% de las
  manipuladas. La validación queda con 61 auténticas únicas.
- **Lectura:** es más limpio metodológicamente, pero chico: con 61 negativos el
  AUC se mueve ±0.05. Repetir con 3 seeds y sumar COCOInpaint.
- **Evidencia:** `src/prepare_imd2020.py`; `docs/pipeline/data.md`.

## E8 — Umbral por balanced accuracy vs F1

**Datos:** validación pareada de IMD2020 (200 positivas, 61 auténticas)

- **Pregunta:** ¿qué criterio elegir para el umbral en un conjunto desbalanceado?
- **Qué se hizo:** se compararon el umbral que maximiza F1 contra el que maximiza
  balanced accuracy. El checkpoint guarda `thr` y `thr_f1`; `eval.py` permite
  forzar uno u otro y reporta TPR a FPR fijo (1%, 5%, 10%).
- **Resultado:** con F1, el óptimo se corre a predecir positivo: umbral 0.15 →
  85% de falsos positivos sobre las auténticas. Por eso el default es balanced
  accuracy. El bootstrap remuestrea escenas, no imágenes; con 61 escenas el IC
  95% es ±0.05 o más.
- **Lectura:** en un conjunto desbalanceado el umbral importa más que el modelo.
  Reportar balanced accuracy, AUC, AP y TPR@FPR es más honesto que accuracy o F1.
- **Evidencia:** `src/train.py` y `src/eval.py`;
  `docs/pipeline/evaluation.md`.

