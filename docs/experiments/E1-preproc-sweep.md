# E1 — Barrido de preprocesamiento antes de TruFor

| Campo | Valor |
|---|---|
| **Estado** | Medido, frágil |
| **Fecha** | No registrada; rama `testing` con commits del 2 de noviembre de 2026 |
| **Commit / rama** | `testing`: `scripts/preproc_test.py`; `local`: `src/preprocess.py`, `src/detect.py` |
| **Evidencia** | `testing:scripts/preproc_test.py`; `local:src/detect.py` (`THRESHOLDS`); `local:README.md` §2.4 |
| **Datos** | 21 imágenes propias: 10 auténticas y 11 manipuladas |
| **Configuración** | Lado máximo 1000 px; 5 folds; filtros gaussianos, Sobel y Laplaciano |
| **Comando** | `python scripts/preproc_test.py --root pruebas --max-size 1000 --folds 5` |

## Hipótesis

TruFor mira huellas de bajo nivel (ruido del sensor, artefactos de compresión).
Algunos filtros podrían realzar esas huellas y mejorar la detección; otros
podrían borrarlas. Había que medirlo, no asumirlo.

## Qué se hizo

Se compararon combinaciones de filtros aplicados **antes** de TruFor:

- Suavizado gaussiano con σ = 0.5, 1.0 y 2.0.
- Sobel con kernel 3.
- Laplaciano en modo residuo o realce (cantidad 0.5 o 1.0).
- La opción de no aplicar cada filtro.

El script `preproc_test.py` genera todas las combinaciones permitidas, corre
TruFor sobre cada imagen y cada configuración, y evalúa con validación cruzada
de 5 folds. El umbral se elige sin mirar la imagen que se clasifica. Las métricas
principales son balanced accuracy y F1; también se reporta el umbral elegido.

## Resultado

Ganó `log05` (Gauss σ=0.5 → Laplaciano) con umbral **0.1315**:

| Configuración | Umbral | Balanced accuracy (CV) |
|---|---:|---:|
| `log05` | 0.1315 | **0.764** |
| `raw` (sin filtro) | 0.3525 | 0.718 |

La diferencia es de **una imagen** sobre 21. El README de `local` lo dice
explícitamente: “hay que confirmarlo con más datos antes de confiar en él”.

## Lectura

El resultado alcanzó para dejar `log05` como configuración calibrada en
`detect.py` de la rama `local`, pero no para afirmar que sea una mejora general.
Es un experimento exploratorio, no una conclusión metodológica.

## Límites

- 21 imágenes es una muestra muy chica; un solo caso cambia la métrica.
- No se conservaron las 21 imágenes ni los CSV del barrido.
- No se registró la fecha exacta ni la versión de TruFor usada.
- El resultado está repartido entre dos ramas: el script en `testing`, la
  variante y los umbrales en `local`.
- **Hoy no se puede reproducir desde `main`**: `preproc_test.py` no está en
  `main` y `log05` tampoco existe en `src/preprocess.py`.

## Artefactos

Ninguno conservado en el repo. El script está en `testing`; la implementación de
`log05` y los umbrales están en `local`.

## Reproducción

Para reproducirlo desde `main` habría que:

1. Portar `scripts/preproc_test.py` y adaptarlo a la API actual de
   `src/preprocess.py` y `src/detect.py`.
2. Agregar la variante `log05` a `src/preprocess.py`.
3. Conseguir un conjunto etiquetado más grande que 21 imágenes.

Comando original, en la rama `testing`:

```bash
python scripts/preproc_test.py --root pruebas --max-size 1000 --folds 5
```
