# E0 — TruFor solo: muestras oficiales y casos sintéticos

| Campo | Valor |
|---|---|
| **Estado** | Medido |
| **Fecha** | No registrada; rama `testing` con commits de octubre/noviembre de 2026 |
| **Commit / rama** | `testing` (punta `4b6d64c`); resultados en `testing:README.md` |
| **Evidencia** | `testing:README.md` §2.4 y §5; `scripts/make_pruebas.py` |
| **Datos** | 4 imágenes oficiales de TruFor + 4 casos sintéticos generados con PIL |
| **Configuración** | TruFor preentrenado y congelado; umbral 0.5; sin entrenamiento |
| **Comando** | `python scripts/make_pruebas.py` y `python src/detect.py pruebas/ --viz` |

## Hipótesis

Antes de entrenar un clasificador, había que verificar que TruFor funciona en el
entorno y entender su comportamiento en casos con ground-truth conocido.

## Qué se hizo

Se corrieron las cuatro imágenes de muestra que trae TruFor (`pristine1.jpg`,
`pristine2.jpg`, `tampered1.png`, `tampered2.png`) y se fabricaron cuatro casos
con PIL sobre una misma imagen base:

- **A**: copy-move, una región copiada y pegada dentro de la misma imagen.
- **B**: splicing, un trozo traído de otra imagen.
- **C**: control, la imagen base sin tocar.
- **D**: el mismo splicing de B, re-guardado en JPEG calidad 70.

## Resultado

Muestras oficiales:

| Imagen | Score | Veredicto |
|---|---:|---|
| `pristine1.jpg` | 0.1940 | AUTÉNTICA |
| `pristine2.jpg` | 0.2002 | AUTÉNTICA |
| `tampered1.png` | 0.9962 | MANIPULADA |
| `tampered2.png` | 0.9979 | MANIPULADA |

Casos sintéticos:

| Caso | Qué es | Score | Veredicto |
|---|---|---:|---|
| `A_copymove.png` | región copiada y pegada en la misma imagen | 0.999 | MANIPULADA ✓ |
| `B_splicing.png` | trozo de otra imagen pegado | 0.998 | MANIPULADA ✓ |
| `C_control.png` | imagen base sin tocar | 0.200 | AUTÉNTICA ✓ |
| `D_splicing_jpeg70.jpg` | el caso B re-guardado en JPEG 70 | 0.926 | MANIPULADA ✓ |

## Lectura

TruFor separa muy bien los casos sintéticos y las muestras oficiales. La
recompresión JPEG 70 baja el score de 0.998 a 0.926: sigue detectando, pero se
pierde margen. Eso anticipa la limitación central del detector: las huellas de
bajo nivel son frágiles frente a recompresión, redimensionado y filtros.

El umbral 0.5 es el default de TruFor, no una calibración para este proyecto.
Sobre imágenes de otra naturaleza el umbral puede correrse.

## Límites

- Son cuatro casos sintéticos, no un benchmark.
- No se guardaron las imágenes generadas (`pruebas/` está ignorado) ni los JSON
  de salida.
- Los scores pueden variar levemente entre CPU y GPU.

## Artefactos

Ninguno conservado en el repo. La tabla de resultados está en
`testing:README.md`; el generador de casos está en `scripts/make_pruebas.py`.

## Reproducción

Requiere `bash scripts/get_trufor.sh` y las imágenes de TruFor en
`third_party/trufor/images/`:

```bash
python scripts/make_pruebas.py
python src/detect.py pruebas/ --viz
```

El script `make_pruebas.py` está en `main`; la tabla de resultados quedó en la
rama `testing`.
