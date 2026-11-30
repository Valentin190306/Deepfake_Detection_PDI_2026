# Flujo completo en Colab (T4)

`notebooks/train_colab.ipynb` es el workflow end-to-end. Esta página explica el
orden, las variables y qué hacer cuando la sesión se corta.

El notebook está pensado para una **T4**. No reinstala `torch`: Colab ya trae una
build con CUDA y reinstalarlo suele romper la GPU.

## Variables de configuración

En la celda de configuración inicial (después de montar Drive):

| Variable | Default | Qué controla |
|---|---|---|
| `BASE` | `/content/drive/MyDrive/pdi` | datos, cache y checkpoints persistentes |
| `VARIANT` | `raw` | variante de `src/preprocess.py` |
| `MAP_SIZE` | `384` | lado `S` de entrada del clasificador |
| `MAX_SIDE` | `1280` | límite de memoria para TruFor en la T4 |
| `CACHE_KEY` | `raw__s384__ms1280` | nombre del cache |
| `RUN` | `swin_linear` | qué corrida se entrena y evalúa |

`RUN` elige una de estas configuraciones:

| `RUN` | Flags | Qué mide |
|---|---|---|
| `swin_linear` | `--backbone swin_t --ft linear --lr 1e-3` | transfer learning: ¿alcanzan los features preentrenados? |
| `swin_partial` | `--backbone swin_t --ft partial` | punto medio; suele ser el mejor con pocos datos |
| `swin_full` | `--backbone swin_t --ft full` | fine-tuning real |
| `scratch` | `--backbone scratch --drop 0.15` | control histórico: ViT desde cero |

Cambiar `RUN` cambia `RUN_DIR` y los flags de entrenamiento y evaluación. No hay
que editar rutas a mano.

## Orden de ejecución

| Sección | Qué hace | Persistente |
|---|---|---|
| 0. GPU | verifica T4 y CUDA | — |
| 1. Repo y dependencias | clona, hace pull e instala `requirements.txt` | repo en `/content/repo` |
| 2. Verificación | baja TruFor y corre el smoke test | `third_party/` |
| 3. IMD2020 | descarga Kaggle y prepara `--pairs balanced` | `BASE/data` |
| 3c. COCOInpaint | descarga HuggingFace y prepara el segundo dataset | `BASE/data/coco_inpaint` |
| 4. Extracción | TruFor → `.npz`, reanudable | `BASE/cache` |
| 5. Empaquetado | `.npz` → `.npy` local + manifest mezclado | `/content/packed` (local) |
| 6. Smoke test | 2 épocas, 20 pasos | `BASE/runs/smoke_*` |
| 7. Entrenamiento | corrida completa, reanudable | `BASE/runs/<RUN>` |
| 7b. Diagnóstico | ¿la rama propia aporta sobre TruFor? | imprime |
| 8. Evaluación | métricas, figuras, por dataset | `BASE/runs/<RUN>/eval` |
| 9. Test externo | opcional, otro manifest | `BASE/runs/eval_ext` |
| 10. Imágenes propias | demo con el pipeline completo | muestra |

## Lo que hay que repetir en cada sesión

El disco de Colab se borra al cerrar. Lo que está en `BASE` (Drive) sobrevive.

Al volver a entrar:

1. Verificar GPU.
2. Montar Drive, clonar o hacer pull, instalar dependencias.
3. `bash scripts/get_trufor.sh` (es idempotente).
4. **Re-empaquetar** los dos datasets: `/content/packed` es local y se perdió.
5. Volver a lanzar el entrenamiento: retoma desde `last.pt`.

La extracción de mapas y el entrenamiento son reanudables. El empaquetado no: se
regenera en ~3 minutos.

## Presupuesto de tiempo en T4

| Paso | Tiempo aprox. |
|---|---|
| descarga IMD2020 (600 MB) | 1–2 min |
| preparación + manifest | 1–2 min |
| extracción TruFor (2424 imágenes, `max-side 1280`) | 30–60 min |
| extracción con `--pairs balanced` (1042 imágenes) | 25–30 min |
| descarga + preparación COCOInpaint (1260 pares) | 3–5 min |
| extracción TruFor COCOInpaint (~2520 imágenes) | 10–15 min |
| empaquetado de los dos datasets | ~3 min |
| 150 épocas Swin-T `partial` | 1.5–2.5 h |
| 150 épocas Swin-T `linear` | 40–60 min |

`linear` es la corrida más barata y la primera que conviene hacer: si los
features congelados ya separan, el fine-tuning tiene poco margen.

## Puntos delicados

- **`--pairs balanced` cambia los grupos** de 1606 a 264. El split viejo no los
  conoce y `apply_splits` falla a propósito. El notebook borra
  `{BASE}/runs/splits.json` después de preparar IMD2020.
- **Un cache por dataset**. IMD y COCO van a `BASE/cache` y `BASE/cache/coco`.
  `pack_cache.py` empaqueta todos los `.npz` del directorio, así que no hay que
  apuntarlo a la carpeta padre.
- **El paquete es local**. `/content/packed` no sobrevive a la sesión; `BASE` sí.
- **El tamaño tiene que coincidir**. `--size` de `train.py` y `eval.py` debe ser
  el `MAP_SIZE` con el que se empaquetó.
- **El smoke test no se mira para métricas**. Sirve para confirmar que baja la
  loss, que el split tiene las dos clases y que el modelo carga.
- **La validación mezcla datasets**. Mirar siempre `--by-dataset`; el número
  global mezcla IMD2020 (inflado) con COCOInpaint (out-of-domain).

## Qué produce

```text
BASE/
  data/
    manifest.csv
    coco_inpaint/manifest.csv
    manifest_all.csv
  cache/
    raw__s384__ms1280/
    coco/raw__s384__ms1280/
  runs/
    splits.json
    smoke_swin_linear/
    swin_linear/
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

## Cómo verificar

```bash
# ¿el split tiene las dos clases?
python - <<'PY'
import json
s = json.load(open("/content/drive/MyDrive/pdi/runs/splits.json"))
print(s["counts"])
PY

# ¿el entrenamiento avanza?
tail -n 5 /content/drive/MyDrive/pdi/runs/swin_linear/log.csv
```

Checklist:

```text
[ ] GPU T4 activa
[ ] Drive montado y BASE existe
[ ] TruFor verificado (~0.20 / ~0.99)
[ ] manifest con grupos y etiquetas
[ ] cache completo para los dos datasets
[ ] packed regenerado en esta sesión
[ ] split con train y val de las dos clases
[ ] smoke test con loss bajando
[ ] corrida completa retomando desde last.pt
[ ] evaluación con --by-dataset
```

## Errores comunes

- **La descarga anónima de Kaggle falla**: cargar `KAGGLE_USERNAME` y
  `KAGGLE_KEY` en los Secretos de Colab.
- **Se corta la sesión**: volver a correr 1→4, re-empaquetar y relanzar el
  entrenamiento. No se pierde lo que está en Drive.
- **`apply_splits` falla**: el manifest cambió y el split no conoce los grupos.
  Borrar `runs/splits.json` y volver a entrenar.
- **OOM al extraer**: bajar `MAX_SIDE`. El script ya reintenta en CPU, pero es
  lento.
- **OOM al entrenar**: bajar `--bs` o `--size`; el cache ya está en disco.
- **`timm` no baja los pesos**: verificar que se instaló `timm==1.0.30` de
  `requirements.txt`. Con 0.9.x y `huggingface_hub` 2.x la descarga falla.
- **`best.pt` no aparece**: la validación quedó con una sola clase (AUC `NaN`) o
  el entrenamiento no llegó a la primera época.

## Enlaces

- Notebook: [`notebooks/train_colab.ipynb`](../../notebooks/train_colab.ipynb)
- [Datos](data.md)
- [TruFor y cache](trufor.md)
- [Entrenamiento](training.md)
- [Evaluación](evaluation.md)
- [Inferencia](inference.md)
- [Glosario de términos](../glossary.md)
