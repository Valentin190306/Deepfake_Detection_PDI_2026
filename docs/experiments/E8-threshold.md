# E8 — Umbral por balanced accuracy vs F1

| Campo | Valor |
|---|---|
| **Estado** | Medido, anecdótico |
| **Fecha** | 5 de noviembre de 2026 (commit) |
| **Commit / rama** | `996110d`; `main` |
| **Evidencia** | [`docs/pipeline/evaluation.md`](../pipeline/evaluation.md); `best_threshold()` en `src/train.py`; `src/eval.py` |
| **Datos** | Validación pareada de IMD2020: 200 positivas y 61 auténticas (77% manipulada) |
| **Configuración** | Umbral elegido por balanced accuracy vs F1 |
| **Comando** | `python src/train.py ...` y `python src/eval.py ...` |

## Hipótesis

En un conjunto desbalanceado, el umbral que maximiza F1 puede correrse hacia
predecir positivo. Había que comparar ese criterio contra balanced accuracy,
que pondera igual las dos clases.

## Qué se hizo

Se compararon dos formas de elegir el umbral:

- **F1**: el umbral que maximiza F1 sobre la validación.
- **Balanced accuracy**: el promedio de recall y especificidad.

El checkpoint guarda los dos: `thr` (balanceado) y `thr_f1` (para comparar).
`eval.py` permite forzar un umbral con `--threshold` o usar el de F1 con
`--thr-f1`.

También se agregaron métricas que no dependen del umbral elegido: **TPR a FPR
fijo** (1%, 5%, 10%). La pregunta de uso real es “cuántas trucadas detecto si
acepto 5% de falsos positivos”, no un umbral único.

## Resultado

- Con F1, el óptimo se corre hacia predecir positivo: **thr 0.15 → 85% de falsos
  positivos** sobre las auténticas.
- Por eso el default pasó a **balanced accuracy**.
- El bootstrap de `eval.py` remuestrea **escenas**, no imágenes: las ~3
  variantes de una misma foto no son independientes. Con 61 escenas, el IC 95%
  es ancho (±0.05 o más).

## Lectura

El umbral importa más que el modelo en un conjunto desbalanceado. Un umbral
elegido por F1 puede hacer que casi cualquier foto buena se marque como trucada.
Reportar balanced accuracy, AUC, AP y TPR a FPR fijo es más honesto que reportar
solo accuracy o F1.

## Límites

- El 85% de falsos positivos está reportado en README, sin `predictions.csv` que
  lo respalde.
- La validación es chica (61 auténticas), así que el umbral es inestable.
- No se comparó el umbral en COCOInpaint por separado.

## Artefactos

Ninguno conservado en el repo. La lógica está en `src/train.py` y `src/eval.py`.

## Reproducción

```bash
# Entrenamiento: guarda thr y thr_f1 en best.pt
python src/train.py ... --out runs/swin_partial

# Evaluación con el umbral balanceado guardado
python src/eval.py ... --ckpt runs/swin_partial/best.pt --out runs/eval --split val

# Evaluación con el umbral de F1
python src/eval.py ... --ckpt runs/swin_partial/best.pt --out runs/eval_f1 --thr-f1

# Umbral forzado
python src/eval.py ... --ckpt runs/swin_partial/best.pt --threshold 0.6
```
