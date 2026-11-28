# E7 — `--pairs balanced` vs manifest completo

| Campo | Valor |
|---|---|
| **Estado** | Medido |
| **Fecha** | 5 de noviembre de 2026 (commit) |
| **Commit / rama** | `493183c`; `main` |
| **Evidencia** | [`docs/pipeline/data.md`](../pipeline/data.md); `src/prepare_imd2020.py` |
| **Datos** | IMD2020, escenas con las dos clases |
| **Configuración** | `--pairs off/unique/balanced` |
| **Comando** | `python src/prepare_imd2020.py ... --pairs balanced` |

## Hipótesis

El agrupamiento por contenido resuelve la fuga (la misma foto en train y en
validación), pero no la **confusión escena ↔ clase**. Si una manipulada sale de
una escena que nunca aparece como auténtica, el modelo puede aprender “esta foto
es trucada” mirando el fondo, el encuadre o el tamaño, en vez de “esta zona está
editada”.

## Qué se hizo

Se recortó el manifest a las escenas que tienen **las dos clases**:

| Modo | Qué deja | Filas | Imágenes únicas | `pos_weight` |
|---|---|---:|---:|---:|
| `off` | todo | 2424 | 2424 | 0.21 |
| `unique` | solo escenas mixtas, una fila por archivo | 1042 | 1042 | 0.34 |
| `balanced` | escenas mixtas, una auténtica por cada variante | 1552 | 1042 | **1.00** |

En `balanced`:

- Cada escena pesa lo mismo en las dos clases: una escena con 1 auténtica y 3
  variantes aporta 3 auténticas y 3 manipuladas.
- Las copias apuntan al mismo archivo, no se duplican bytes.
- `extract_maps.py` deduplica por `stem` antes de correr TruFor: una inferencia
  por foto, no 2.9.
- `train.py` y `eval.py` deduplican la **validación** para que una foto repetida
  no pese varias veces en el umbral ni en las métricas. El train conserva las
  repeticiones a propósito.
- Las 2 escenas con 2 auténticas distintas usan round-robin.
- Si se descarta una manipulada por tamaño de máscara, su auténtica duplicada
  también se cae, para no romper el 1:1.

## Resultado

- De **1606 escenas**, solo **264 tienen las dos clases**.
- Se descartan 1194 escenas solo-manipuladas (1234 imágenes) y 148
  solo-auténticas: **−61% de las manipuladas**.
- Con `--val-frac 0.25`, la validación queda con **61 auténticas únicas** y 61
  escenas (400 filas antes de deduplicar).
- `pos_weight ≈ 1.0`: la loss no compensa nada.

## Lectura

El conjunto 1:1 es más limpio metodológicamente, pero queda chico. Con 61
negativos, el AUC se mueve ±0.05 con cualquier cambio, y `train.py` elige el
mejor checkpoint por AUC, así que puede quedarse con una época de suerte.

Por eso la recomendación es repetir con 3 seeds (`--seed`) y reportar media ±
desvío. Aun así, con 264 escenas de IMD el techo de generalización es bajo: eso
es lo que motiva sumar COCOInpaint en vez de confiar solo en este recorte.

## Límites

- No hay resultados de las 3 seeds en el repo.
- El recorte descarta la mayor parte de las manipuladas de IMD2020.
- La validación chica hace que el AUC sea inestable.
- Al cambiar de modo hay que borrar `runs/splits.json`: los grupos pasan de 1606
  a 264 y `apply_splits` falla si el split no los conoce.

## Artefactos

Ninguno conservado en el repo. Los números están en
[`docs/pipeline/data.md`](../pipeline/data.md) y la lógica en
`src/prepare_imd2020.py`.

## Reproducción

```bash
python src/prepare_imd2020.py --src <carpeta_kaggle> --out data --prefix imd_ \
    --group-by content --pairs balanced
```

Antes de entrenar, borrar el split viejo:

```bash
rm -f runs/splits.json
```
