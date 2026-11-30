# E6 — Agrupamiento por contenido vs por nombre

| Campo | Valor |
|---|---|
| **Estado** | Medido |
| **Fecha** | 2 de noviembre de 2026 (commit) |
| **Commit / rama** | `9b4c315`; `main` |
| **Evidencia** | [`docs/pipeline/data.md`](../pipeline/data.md); `src/prepare_imd2020.py` |
| **Datos** | IMD2020 (repack de Kaggle: 2010 manipuladas + 414 auténticas) |
| **Configuración** | `--group-by content`, dHash + NCC fuera de la máscara, complete-linkage |
| **Comando** | `python src/prepare_imd2020.py --src <kaggle> --out data --prefix imd_ --group-by content` |

## Hipótesis

IMD2020 empareja cada manipulada con su original. Si el original cae en train y
su versión editada en validación, la métrica mide memorización. El split tiene
que agrupar por **escena**, no por archivo. La pregunta era cómo definir
“escena” en el repack de Kaggle, donde los nombres no son confiables.

## Qué se hizo

Se compararon dos políticas:

- `name`: usar la carpeta o el nombre del archivo.
- `content`: comparar las imágenes entre sí, ignorando el nombre.

El método `content`:

1. **dHash** como filtro barato de candidatos (`--dhash-candidates`, default 16).
2. **NCC** (correlación normalizada) como confirmación, calculada **ignorando la
   zona editada** (máscara del manipulada, dilatada).
3. **Complete-linkage**: dos grupos se unen solo si **todos** sus pares superan
   `--ncc-threshold` (default 0.90). Single-linkage encadena y termina fusionando
   escenas distintas.
4. Solo se comparan imágenes del **mismo tamaño**: reescalar inventa parecidos.

## Resultado

| Política | Grupos | Fugas train/validación |
|---|---:|---|
| `content` | **1606** | **0 familias partidas** |
| `name` | 2131 | 186 de 487 imágenes de validación (38%) con una gemela en train |

Otros números medidos:

- Solo **38 de 414** auténticas comparten id con una manipulada; de esas, la
  mayoría no son la misma foto (correlación mediana 0.71, 29% por debajo de 0.5).
- NCC de la misma foto: ~0.99.
- NCC de dos fotos distintas: 0.02.
- p99.9 en IMD2020: 0.79.
- Solo 0.06% de los pares supera 0.90.
- Costo: ~35 s y ~80 MB de RAM.
- En el mismo relevamiento del repack se contaron 45 pares de archivos duplicados
  literalmente y hasta 17 versiones de una misma foto bajo ids distintos.

## Lectura

Agrupar por nombre en el repack de Kaggle es agrupar casi al azar. El
agrupamiento por contenido evita fuga real entre train y validación y es la base
del split actual.

## Límites

- Quedan 148 auténticas sin manipulada relacionada: no hay nada que agrupar.
- El repack no tiene EXIF (se borró), que habría dado el emparejamiento exacto.
- El método depende de que las imágenes tengan el mismo tamaño; resoluciones
  distintas no se comparan.
- Es una medición sobre un repack específico; si cambia el release de IMD2020,
  hay que recalcular.

## Artefactos

La lógica está en `src/prepare_imd2020.py`; los números están en 
[`docs/pipeline/data.md`](../pipeline/data.md).

## Reproducción

```bash
python src/prepare_imd2020.py --src <carpeta_kaggle> --out data --prefix imd_ \
    --group-by content --dry-run
```

El `--dry-run` muestra cuántos pares imagen–máscara encontró y cuántos grupos
quedan antes de escribir nada.
