# Glosario

Definiciones de los términos de machine learning que aparecen en el proyecto.
Está pensado para leer el repo sin tener que buscar cada palabra suelta: primero
los términos clave, después tablas por categoría y al final los pares que más se
confunden.

## Cómo leer el glosario

- **Término en español** y, entre paréntesis, el nombre que aparece en el código o
  en la literatura.
- **En el proyecto** indica dónde se usa: archivo, flag, columna o artefacto.
- **No confundir con** aclara los pares que se prestan a confusión.
- Las fórmulas van en `código` para que se vean igual en GitHub, en un PDF y en
  la terminal.
- El glosario explica conceptos; **no reporta resultados**. Las métricas y su
  evidencia están en [`docs/experiments/`](experiments/resumen.md).

Mapa rápido de las relaciones principales:

```text
score de TruFor ──► logit(score) ──► prior
                                      │
imagen + mapas ──► backbone ──► vit_logit
                                      │
                                      ▼
                    logit_final = vit_logit + alpha · prior
                                      │
                                      ▼
                                  sigmoid
                                      │
                                      ▼
                                probabilidad p
                                      │
                                      ▼
                         p >= thr  →  MANIPULADA
```

---

## Términos clave

<a id="loss"></a>
### Loss (pérdida)

**Qué es:** función que mide el error de una predicción y produce la señal para
ajustar los pesos. El entrenamiento la minimiza; no es una métrica para reportar.

**Fórmula:** para clasificación binaria, `BCE = −[y·log(p) + (1−y)·log(1−p)]`.

**En el proyecto:** `src/train.py` usa `BCEWithLogitsLoss` sobre el logit final y
suma `aux_weight · BCE(vit_logit, y)`. La loss auxiliar supervisa la rama propia.

**No confundir con:** una métrica. Accuracy, F1 o AUC evalúan; la loss entrena.

<a id="logit"></a>
### Logit

**Qué es:** salida cruda del modelo antes de `sigmoid` o `softmax`. Es cualquier
número real; no está acotada a `[0, 1]`.

**Relación:** `p = sigmoid(logit)` y `logit = log(p / (1−p))`.

**En el proyecto:** `logit_final = vit_logit + alpha · logit(score_TruFor)`.
`vit_logit` es la rama propia; `alpha` regula el prior.

**No confundir con:** probabilidad. Un logit de `0` equivale a `p = 0.5`; uno de
`2`, a `p ≈ 0.88`.

<a id="probabilidad-y-umbral"></a>
### Probabilidad y umbral

**Qué es:** la probabilidad `p` es la salida del modelo en `[0, 1]` después de
`sigmoid`. El umbral `thr` es el corte que convierte `p` en decisión:
`p >= thr` → manipulada.

**En el proyecto:** el checkpoint guarda `thr` (balanced accuracy) y `thr_f1`
(F1). `eval.py --threshold` fuerza uno; `--thr-f1` usa el de F1. `detect.py` usa
`0.5` solo para TruFor.

**No confundir con:** el score de TruFor, que es otra probabilidad y otro modelo.

<a id="prior"></a>
### Prior

**Qué es:** información que se le da al modelo antes de que aprenda. Acá es el
score global de TruFor.

**En el proyecto:** entra como token/vector (`--no-score` lo saca) y como término
residual (`alpha · logit(score)`). La idea es que el clasificador aprenda una
corrección sobre TruFor, no desde cero.

**No confundir con:** residual. El prior es la señal; el residual es la forma de
combinarla.

<a id="residual"></a>
### Residual

**Qué es:** la parte que se suma a una predicción base. Acá es
`alpha · logit(score_TruFor)`.

**En el proyecto:** `logit_final = vit_logit + alpha · logit(score)`. `alpha`
arranca en `1` y se aprende. `--no-residual` lo apaga.

**No confundir con:** prior. El prior es el score; el residual es el término que
lo incorpora al logit final.

<a id="split-y-leakage"></a>
### Split y leakage

**Qué es:** split es la partición en train/validación/test. Leakage (fuga) es
cuando información del conjunto de evaluación se filtra al de entrenamiento.

**En el proyecto:** el split es por `group` (escena), no por archivo.
`runs/splits.json` guarda la asignación. Si el original y su manipulada caen en
lados distintos, la validación mide memorización. `--pairs balanced` y el
agrupamiento por contenido atacan ese problema.

**No confundir con:** un split aleatorio por fila. En este dataset sería leakage.

<a id="balanced-accuracy"></a>
### Balanced accuracy

**Qué es:** promedio de recall y especificidad: `(recall + specificity) / 2`.
Pondera igual las dos clases, así que no la domina la clase más frecuente.

**En el proyecto:** `best_threshold()` elige `thr` maximizando balanced accuracy.
Con una validación 77% manipulada, F1 corre el umbral hacia predecir positivo y
puede dar 85% de falsos positivos sobre auténticas.

**No confundir con:** accuracy. En un conjunto desbalanceado, accuracy puede ser
alta prediciendo casi siempre la clase mayoritaria.

<a id="auc"></a>
### AUC

**Qué es:** área bajo la curva ROC. Se interpreta como la probabilidad de que una
muestra positiva elegida al azar tenga más score que una negativa elegida al azar.
Es independiente del umbral.

**En el proyecto:** `train.py` guarda `best.pt` según AUC de validación; `eval.py`
reporta AUC y, con `--bootstrap`, su IC 95% remuestreando escenas. `train.py`
imprime el AUC del baseline de TruFor.

**No confundir con:** accuracy o F1, que dependen del umbral. Un AUC alto no
garantiza buen comportamiento en el punto de operación elegido.

<a id="fine-tuning"></a>
### Fine-tuning

**Qué es:** seguir entrenando un modelo preentrenado con datos nuevos. Se
distingue de transfer learning (reutilizar features) y de linear probe (entrenar
solo la cabeza).

**En el proyecto:** `--ft linear/partial/full`. `linear` congela el backbone pero
entrena stem, norma final y cabeza; `partial` descongela las últimas
etapas/bloques; `full` entrena todo con `--lr-backbone` y `--layer-decay`.

**No confundir con:** `--ft linear` no es un linear probe puro: el stem queda
entrenable para que los mapas puedan entrar.

<a id="metrica-vs-loss"></a>
### Métrica vs loss

**Qué es:** la loss se minimiza durante el entrenamiento; la métrica se reporta
para evaluar. Una métrica puede ser no diferenciable o depender de un umbral.

**En el proyecto:** `log.csv` tiene `train_loss`, `val_loss` y métricas (`acc`,
`bal_acc`, `f1`, `auc`, `ap`). `best.pt` se elige por AUC, no por loss.

**No confundir con:** elegir el checkpoint por la loss más baja. Acá el criterio
es AUC de validación.

---

## Fundamentos

| Término | Definición | En el proyecto |
|---|---|---|
| Machine learning (ML) | Métodos que aprenden patrones a partir de datos en vez de reglas escritas a mano. | El clasificador aprende de manifests etiquetados. |
| Deep learning (DL) | ML con redes neuronales de varias capas. | TruFor y el clasificador son redes profundas. |
| Modelo | Función parametrizada que mapea una entrada a una salida. | TruFor + clasificador. |
| Clasificador | Modelo que asigna una clase o probabilidad a una muestra. | Clasificador binario sobre los mapas. |
| Entrenamiento | Proceso de ajustar los parámetros para minimizar la loss. | `src/train.py`. |
| Inferencia | Usar un modelo ya entrenado para predecir. | `predict.py` (pipeline completo), `detect.py` (TruFor solo), `app.py` y la sección 10 del notebook. |
| Predicción | Salida del modelo para una muestra. | Probabilidad `p` y veredicto. |
| Aprendizaje supervisado | Se entrena con pares entrada–etiqueta. | Cada imagen tiene `label` 0 o 1. |
| Clasificación binaria | Problema con dos clases posibles. | Auténtica vs manipulada. |
| Etiqueta (label) | Valor objetivo que el modelo intenta predecir. | Columna `label`: 0 auténtica, 1 manipulada. |
| Clase positiva / negativa | Positiva es el evento que se detecta; negativa es su ausencia. | Positiva = manipulada. |
| Muestra (sample) | Un ejemplo individual del dataset. | Una fila del manifest / una imagen. |
| Feature (característica) | Representación numérica que usa el modelo. | RGB, mapa de TruFor, mapa de confianza. |
| Representación | Forma en que se codifica la entrada para el modelo. | Mapas normalizados a `S×S` y RGB. |
| Dataset | Conjunto de datos. | IMD2020 y COCOInpaint. |
| Train / validación / test | Particiones para entrenar, ajustar y medir. | Train/val en `splits.json`; test externo con `--split all`. |
| Split | Asignación de muestras o grupos a cada partición. | Por `group`, no por archivo. |
| Fuga de datos (leakage) | Información de evaluación que se filtra al entrenamiento. | Original y manipulada en lados distintos. |
| Overfitting | El modelo memoriza train y no generaliza. | Riesgo con pocas imágenes y ViT desde cero. |
| Underfitting | El modelo no aprende ni siquiera el train. | Modelo demasiado chico o mal entrenado. |
| Generalización | Rendimiento sobre datos no vistos. | COCOInpaint como conjunto out-of-domain. |
| Distribution shift | Test tiene otra distribución que train. | Fotos propias, recompresión, capturas. |
| Out-of-domain (OOD) | Datos de una distribución distinta a la de entrenamiento. | COCOInpaint cuando IMD2020 es el train. |
| Desbalance de clases | Una clase aparece mucho más que la otra. | IMD2020 completo ~5:1; `--pairs balanced` lo lleva a 1:1. |
| Prevalencia | Proporción de positivos en un conjunto. | La validación pareada es ~77% manipulada. |
| Reproducibilidad | Poder obtener el mismo resultado con los mismos datos y configuración. | `--seed`, `splits.json`, `config.json`. |
| Smoke test | Prueba rápida para confirmar que el pipeline funciona. | 2 épocas y 20 pasos en el notebook. |
| Pipeline | Cadena de etapas que transforman datos en un resultado. | Datos → TruFor → cache → train → eval. |
| End-to-end | De la entrada cruda a la salida final. | Imagen → probabilidad de manipulación. |
| Artefacto | Archivo producido por una etapa. | Cache, `packed`, checkpoints, `metrics.json`. |

---

## Modelo y entrenamiento

| Término | Definición | En el proyecto |
|---|---|---|
| Parámetro | Valor que el modelo aprende durante el entrenamiento. | Pesos y biases de la red. |
| Hiperparámetro | Configuración elegida antes de entrenar. | `--lr`, `--bs`, `--epochs`, `--ft`. |
| Peso (weight) | Parámetro de una capa lineal o convolucional. | Matrices del backbone y la cabeza. |
| Bias (sesgo) | Término aditivo de una capa. | Bias de la cabeza y de las convoluciones. |
| [Logit](#logit) | Salida cruda antes de sigmoid/softmax. | `vit_logit` y `logit_final`. |
| Sigmoid | Función que lleva un real a `(0, 1)`. | Convierte el logit en probabilidad. |
| Softmax | Normaliza un vector de logits para que sume 1. | TruFor la usa por píxel en `pred`. |
| [Probabilidad](#probabilidad-y-umbral) | Salida en `[0, 1]` que se interpreta como confianza. | `p` del clasificador; score de TruFor. |
| [Umbral](#probabilidad-y-umbral) | Corte que convierte probabilidad en decisión. | `thr`, `thr_f1`, `--threshold`. |
| [Loss](#loss-pérdida) | Función que se minimiza al entrenar. | BCE + loss auxiliar. |
| BCE | Binary cross-entropy, cross-entropy para dos clases. | `BCEWithLogitsLoss` en `train.py`. |
| Cross-entropy | Pérdida estándar para clasificación. | BCE es su caso binario. |
| Regularización | Técnicas que penalizan complejidad para evitar overfitting. | Weight decay, dropout, drop path. |
| Weight decay | Penalización sobre el tamaño de los pesos. | `--wd 0.05`. |
| Dropout | Apaga activaciones al azar durante el entrenamiento. | `--drop`. |
| Drop path | Apaga bloques enteros al azar; también “stochastic depth”. | `--drop-path`. |
| Data augmentation | Transformaciones artificiales de las muestras. | Flips y rot90; nada fotométrico después de TruFor. |
| Época (epoch) | Una pasada completa por el conjunto de entrenamiento. | `--epochs 150`. |
| Batch | Grupo de muestras procesado junto. | `--bs 16`. |
| Step / iteración | Un batch: forward + backward. El update de pesos ocurre cada `--grad-accum` steps. | `--limit-steps` corta el train de cada época. |
| Learning rate (lr) | Tamaño del paso del optimizador. | `--lr`, `--lr-backbone`. |
| Warmup | Subida inicial del learning rate. | `--warmup 10`. |
| Scheduler | Regla que ajusta el learning rate durante el entrenamiento. | Coseno con `--min-lr`. |
| Cosine annealing | Baja el lr siguiendo una curva coseno. | `lr_lambda()` en `train.py`. |
| Optimizador | Algoritmo que actualiza los pesos con el gradiente. | AdamW. |
| AdamW | Adam con weight decay desacoplado. | `torch.optim.AdamW` en `train.py`. |
| Gradiente | Derivada de la loss respecto de los parámetros. | `loss.backward()`. |
| Descenso de gradiente | Algoritmo que actualiza los pesos en dirección opuesta al gradiente. | AdamW es una variante adaptativa. |
| Backpropagation | Regla de la cadena para calcular gradientes. | Autograd de PyTorch. |
| Gradient clipping | Limita la norma del gradiente para estabilizar. | `--clip 1.0`. |
| AMP | Automatic mixed precision: mezcla fp16 y fp32. | fp16 en CUDA, salvo `--no-amp`. |
| EMA | Exponential moving average de los pesos. | `--ema 0.999`. |
| Early stopping | Corta si la validación no mejora durante N épocas. | `--patience 20`. |
| Checkpoint | Pesos y estado guardados. | `best.pt`, `last.pt`. |
| Seed | Semilla de aleatoriedad. | `--seed`. |
| Transfer learning | Reutilizar un modelo preentrenado para otra tarea. | ImageNet → mapas de TruFor. |
| [Fine-tuning](#fine-tuning) | Seguir entrenando un modelo preentrenado. | `--ft partial/full`. |
| Linear probe | Entrenar solo la capa final con el backbone congelado. | `--ft linear` es parecido, pero el stem también entrena. |
| Feature extraction | Usar un backbone congelado como extractor. | Parte de `--ft linear`. |
| Backbone | Red que extrae features de la entrada. | Swin-T, ViT-S, ConvNeXt-T. |
| Stem | Primera capa que ingiere la imagen. | Inflado de 3 a 5 canales. |
| Head | Capa final que produce la predicción. | Lineal a un logit. |
| Embedding | Vector denso que representa una entrada. | Features pooled del backbone. |
| Token | Unidad de una secuencia en un transformer. | Parches del ViT + token de score. |
| Attention | Mecanismo que pondera qué partes de la entrada mirar. | ViT y Swin. |
| Transformer | Arquitectura basada en atención. | ViT, Swin-T. |
| ViT | Vision Transformer: transformer aplicado a parches de imagen. | `vit_s16`, `vit_b16`, `--backbone scratch`. |
| Swin Transformer | Transformer jerárquico con ventanas desplazadas. | `swin_t`, default actual. |
| CNN | Red neuronal convolucional. | `convnext_t` es el control CNN. |
| Patch | Cuadro pequeño de la imagen. | `--patch 16` en el ViT desde cero. |
| Canal | Una dimensión de la entrada o de un feature map. | 5 canales: RGB + mapa + confianza. |
| Feature map | Tensor espacial de activaciones. | Mapas de TruFor y salidas del backbone. |
| Pooling | Reduce la resolución espacial. | Global pooling del backbone. |
| Normalización | Escala las activaciones o la entrada. | Media/desvío de ImageNet; LayerNorm. |
| ImageNet | Dataset masivo usado para preentrenar. | Pesos de `timm`. |
| Preentrenado | Pesos ya entrenados en otra tarea. | `--pretrained`, default activo. |
| Scratch | Entrenar desde cero, sin pesos preentrenados. | `--backbone scratch`. |
| Resolución | Tamaño de la imagen de entrada. | `--size 384`. |

---

## Evaluación

| Término | Definición | En el proyecto |
|---|---|---|
| Métrica | Número que resume el rendimiento. | `acc`, `bal_acc`, `f1`, `auc`, `ap`. |
| Accuracy (exactitud) | Proporción de predicciones correctas. | `acc` en `log.csv` y `metrics.json`. |
| [Balanced accuracy](#balanced-accuracy) | Promedio de recall y especificidad. | `bal_acc`; criterio de `thr`. |
| Precisión (precision) | De lo que el modelo marcó positivo, cuánto era positivo. | `precision` en la curva PR. |
| Recall / sensibilidad | De los positivos reales, cuántos se detectaron. | `recall`; también TPR. |
| Especificidad | De los negativos reales, cuántos se descartaron. | `spec` en `eval.py`. |
| F1 | Media armónica de precisión y recall. | `f1`; `thr_f1`. |
| Matriz de confusión | Tabla de TP, TN, FP y FN. | `metricas.png` y `metrics.json`. |
| TP | Verdadero positivo: manipulada detectada. | `tp`. |
| TN | Verdadero negativo: auténtica descartada. | `tn`. |
| FP | Falso positivo: auténtica marcada como manipulada. | `fp`. |
| FN | Falso negativo: manipulada no detectada. | `fn`. |
| TPR | True positive rate; igual a recall. | `tpr@fpr1/5/10`. |
| FPR | False positive rate; FP sobre todos los negativos. | `tpr@fpr1/5/10`. |
| ROC | Curva de TPR contra FPR al variar el umbral. | `metricas.png`. |
| [AUC](#auc) | Área bajo la curva ROC. | `auc`; criterio de `best.pt`. |
| Curva PR | Curva de precisión contra recall. | `metricas.png`. |
| AP | Average precision: área bajo la curva PR. | `ap`. |
| Calibración | Qué tan bien la probabilidad refleja la frecuencia real. | No se mide en el repo. |
| Bootstrap | Remuestreo con reemplazo para estimar variabilidad. | `--bootstrap 500`. |
| Intervalo de confianza (IC) | Rango plausible del valor real. | IC 95% de AUC y balanced accuracy. |
| Validación cruzada | Varias particiones train/val para estimar rendimiento. | E1 usó 5 folds. |
| Fold | Una partición de la validación cruzada. | 5 folds en `preproc_test.py`. |
| Baseline | Referencia simple. | AUC del score de TruFor. |
| Ablación | Quitar un componente para medir su aporte. | `--no-score`, `--no-residual`. |
| Control | Corrida de referencia. | `--backbone scratch`. |
| By-dataset | Métricas separadas por dataset. | `--by-dataset`; fila `imd` y `coco`. |
| Cross-dataset | Entrenar con un conjunto y medir con otro. | `--split all --dataset coco`. |
| TPR@FPR | TPR aceptando un FPR fijo. | `tpr@fpr1`, `tpr@fpr5`, `tpr@fpr10`. |
| Umbral de operación | Umbral elegido para decidir en producción. | `thr` guardado en el checkpoint. |

---

## Este proyecto

| Término | Definición | En el proyecto |
|---|---|---|
| TruFor | Detector de manipulación preentrenado y congelado. | `src/detect.py`; `third_party/trufor/`. |
| Score de TruFor | Probabilidad global de manipulación que devuelve TruFor. | `score`; baseline del clasificador. |
| Mapa de manipulación | Mapa por píxel con la probabilidad de edición. | `map` en el `.npz`. |
| Mapa de confianza | Mapa por píxel con la confianza de TruFor. | `conf` en el `.npz`. |
| Squash | Resize a `S×S` sin conservar el aspect ratio; no es padding ni crop. | `maps.normalize_maps()`, `--map-size`. |
| [Prior](#prior) | Score de TruFor usado como información previa. | Token/vector y término residual. |
| [Residual](#residual) | Término `alpha · logit(score)` que se suma al logit propio. | `--no-residual` lo apaga. |
| Alpha | Peso aprendido del prior residual. | `alpha` en `model.py`. |
| Loss auxiliar | Supervisión extra sobre `vit_logit`. | `--aux-weight`, default 0.5. |
| Rama propia | Logit del clasificador sin el prior. | `vit_logit`. |
| Scratch | ViT chico entrenado desde cero. | `--backbone scratch`. |
| Variante | Preprocesamiento aplicado antes de TruFor. | `raw`, `jpeg70`, `blur1`, etc. |
| Cache | Carpeta con los `.npz` de una variante. | `cache/<clave>/`. |
| Cache key | Nombre que identifica variante, tamaño y max-side. | `<variante>__s<S>__ms<max>`. |
| `.npz` | Archivo comprimido de NumPy con mapas, score y RGB. | Salida de `extract_maps.py`. |
| Packed | Memmap `.npy` con todos los mapas de un dataset. | `packed/<dataset>__s<S>.npy`. |
| Memmap | Array en disco que se lee sin cargarlo entero en RAM. | `np.load(..., mmap_mode="r")`. |
| Manifest | CSV con archivos, etiquetas y grupos. | `data/manifest.csv`, `manifest_all.csv`. |
| Group | Identificador de escena que se usa para el split. | Columna `group`. |
| `--pairs balanced` | Deja solo escenas con las dos clases y empareja 1:1. | Recorta IMD2020 a 264 escenas. |
| Run | Carpeta de una corrida de entrenamiento. | `runs/swin_partial/`. |
| `config.json` | Configuración con la que se entrenó. | Se escribe en `train.py`. |
| `log.csv` | Una fila por época con loss y métricas. | Se escribe en `train.py`. |
| `metrics.json` | Métricas de evaluación y umbral. | Se escribe en `eval.py`. |
| `predictions.csv` | Probabilidad y predicción por archivo. | Se escribe en `eval.py`. |
| `best.pt` | Mejor checkpoint por AUC de validación. | Lo usan `eval.py` y `predict.py` por defecto. |
| `last.pt` | Última época; permite reanudar. | `train.py` retoma desde acá. |
| `splits.json` | Asignación de grupos a train/val. | `runs/splits.json`. |
| `thr` | Umbral que maximiza balanced accuracy. | Se guarda en `best.pt`. |
| `thr_f1` | Umbral que maximiza F1. | Se guarda para comparar. |
| `--max-side` | Límite de memoria para TruFor; no es una variante. | `--max-side 1280` en la T4. |
| `--map-size` | Lado `S` al que se normalizan los mapas. | `--map-size 384`. |
| `--heat-mode` | Cómo se reduce el mapa de manipulación. | `blend` por defecto. |
| `--conf-mode` | Cómo se reduce el mapa de confianza. | `area` por defecto. |
| `--by-dataset` | Reporta métricas separadas por dataset. | IMD2020 vs COCOInpaint. |
| `--dataset` | Filtra filas por nombre de dataset. | `--dataset coco`. |
| `--split all` | Evalúa todas las filas, sin split guardado. | Test externo o cross-dataset. |
| `--no-score` | Saca el score de TruFor de la entrada. | El residual sigue activo. |
| `--no-residual` | Saca el prior residual. | La loss auxiliar no aplica. |
| `--aux-weight` | Peso de la loss auxiliar. | `0.5` por defecto; `0` la apaga. |
| `--channels` | Canales de entrada. | `maps+rgb` (5) o `maps` (2). |
| `--ft` | Cuánto se entrena del backbone. | `linear`, `partial`, `full`. |
| `--backbone` | Arquitectura del extractor. | `swin_t`, `vit_s16`, `scratch`, etc. |
| `pos_weight` | Peso de la clase positiva en la BCE. | `auto`; ~1.0 con `balanced`. |
| Label smoothing | Suaviza las etiquetas para regularizar. | `--label-smoothing 0.05`. |
| OOM | Out of memory: la GPU se quedó sin memoria. | `extract_maps.py` reintenta en CPU. |
| T4 | GPU de Google Colab usada para entrenar. | 16 GB de VRAM. |
| Colab | Entorno de notebooks de Google. | `notebooks/train_colab.ipynb`. |
| Drive | Almacenamiento persistente de Google. | `BASE=/content/drive/MyDrive/pdi`. |

---

## Manipulación de imágenes

| Término | Definición | En el proyecto |
|---|---|---|
| Manipulación de imágenes | Alteración deliberada del contenido de una imagen. | Objeto de detección del sistema. |
| Auténtica / pristine | Imagen sin manipulación. | `label = 0`; muestras `pristine*.jpg`. |
| Manipulada / tampered | Imagen con una edición. | `label = 1`; muestras `tampered*.png`. |
| Splicing | Pegar una región de otra imagen. | Caso sintético B de E0. |
| Copy-move | Copiar y pegar una región dentro de la misma imagen. | Caso sintético A de E0. |
| Inpainting | Rellenar una zona borrada con contenido generado. | COCOInpaint. |
| Máscara | Región binaria que indica dónde está la edición. | Columna `mask` del manifest. |
| Ground truth | Verdad conocida de una muestra: etiqueta y/o máscara. | Casos sintéticos de E0. |
| Localización | Decir dónde está la manipulación, no solo si existe. | Mapa de manipulación de TruFor. |
| Deepfake | Imagen o video generado/alterado por IA para suplantar identidad. | No es el foco: el proyecto detecta manipulación clásica. |
| Forense de imágenes | Análisis de imágenes para detectar alteraciones. | Área general del proyecto. |
| Recompresión JPEG | Volver a guardar en JPEG, borrando huellas finas. | Variante `jpeg70`; caso D de E0. |
| Ruido de sensor | Patrón de ruido propio de la cámara. | TruFor mira estas huellas de bajo nivel. |

---

## Abreviaturas

| Abreviatura | Significado |
|---|---|
| ML | Machine learning. |
| DL | Deep learning. |
| CV | Computer vision, o cross-validation según el contexto. |
| BCE | Binary cross-entropy. |
| AUC | Area under the ROC curve. |
| AP | Average precision. |
| ROC | Receiver operating characteristic. |
| PR | Precision-recall. |
| TPR | True positive rate (recall). |
| FPR | False positive rate. |
| TP / TN / FP / FN | Verdadero positivo, verdadero negativo, falso positivo, falso negativo. |
| EMA | Exponential moving average. |
| AMP | Automatic mixed precision. |
| ViT | Vision Transformer. |
| CNN | Convolutional neural network. |
| GPU | Graphics processing unit. |
| OOD | Out-of-domain. |
| CI / IC | Confidence interval / intervalo de confianza. |
| RGB | Red, green, blue. |
| JPEG | Formato de imagen con compresión con pérdida. |
| PNG | Formato de imagen sin pérdida. |
| NPZ | Archivo comprimido de NumPy. |
| NPY | Archivo de array de NumPy. |
| CSV | Comma-separated values. |
| JSON | JavaScript object notation. |
| OOM | Out of memory. |

---

## Términos que se confunden

| Par | Diferencia |
|---|---|
| Loss vs métrica | La loss entrena; la métrica evalúa. No siempre se mueven juntas. |
| Accuracy vs balanced accuracy | Accuracy pondera por frecuencia; balanced accuracy pondera igual las clases. |
| Precisión vs recall | Precisión mira los positivos predichos; recall mira los positivos reales. |
| Recall vs especificidad | Recall mide positivos detectados; especificidad, negativos descartados. |
| F1 vs balanced accuracy | F1 combina precisión y recall; balanced accuracy combina recall y especificidad. |
| Logit vs probabilidad | El logit es la salida cruda; la probabilidad es `sigmoid(logit)`. |
| Prior vs residual | El prior es la señal de TruFor; el residual es cómo se suma al logit. |
| Parámetro vs hiperparámetro | El parámetro se aprende; el hiperparámetro se elige. |
| Época vs step | Una época recorre todo el train; un step procesa un batch. |
| Transfer learning vs fine-tuning | Transfer learning reutiliza features; fine-tuning sigue entrenando pesos. |
| Fine-tuning vs linear probe | Fine-tuning mueve el backbone; linear probe solo la cabeza. |
| Validación vs test | Validación ajusta decisiones; test se usa una vez para reportar. |
| Split vs group | Split es la asignación; group es la escena que no se debe partir. |
| Cache vs packed | Cache son `.npz` por imagen; packed es un `.npy` memmap por dataset. |
| Squash vs `--max-side` | Squash estira los mapas a `S×S` después de TruFor; `--max-side` reduce la imagen antes de TruFor conservando el aspecto. |
| Manifest vs dataset | Manifest es el índice CSV; dataset son las imágenes. |
| Score de TruFor vs probabilidad del clasificador | Son dos modelos distintos; el segundo corrige al primero. |
| AUC vs AP | AUC usa TPR/FPR; AP resume precisión/recall. |
| Umbral vs score | El score es continuo; el umbral lo convierte en decisión. |
| By-dataset vs cross-dataset | By-dataset separa métricas; cross-dataset entrena con uno y mide con otro. |
| Calibración vs discriminación | Discriminación ordena; calibración dice si la probabilidad es creíble. |
