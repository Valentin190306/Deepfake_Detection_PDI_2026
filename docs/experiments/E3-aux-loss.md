# E3 — Loss auxiliar para evitar el atajo del prior

| Campo | Valor |
|---|---|
| **Estado** | Reportado |
| **Fecha** | 5 de noviembre de 2026 (commit) |
| **Commit / rama** | `996110d`; `main` |
| **Evidencia** | Mensaje de `996110d`; [`docs/pipeline/training.md`](../pipeline/training.md) y advertencia 7 del README; `src/train.py` |
| **Datos** | IMD2020 con `--pairs balanced` |
| **Configuración** | `--aux-weight 0.5` por defecto; `--aux-weight 0` reproduce E2 |
| **Comando** | `python src/train.py ... --aux-weight 0.5` |

## Hipótesis

Si se supervisa directamente `vit_logit` (la rama sin el prior), el modelo no
puede quedarse en cero y limitarse a atenuar el score de TruFor. La loss
auxiliar debería forzar a la rama propia a aprender algo.

## Qué se hizo

Se agregó una loss auxiliar que suma una supervisión sobre `vit_logit` a la loss
del logit final. El default quedó en `--aux-weight 0.5`.

Flags relacionados:

- `--aux-weight 0`: desactiva la loss auxiliar y reproduce el comportamiento de
  E2.
- `--no-residual`: elimina el prior residual; la loss auxiliar no aplica.
- `--no-score`: elimina el score global de TruFor de la entrada.

## Resultado

No hay una tabla de métricas en el repo. El README afirma que:

- Sin loss auxiliar, el ViT colapsa a calibrar TruFor (E2).
- Con loss auxiliar, la rama propia recibe gradiente propio.
- Con `--no-residual` no aplica.

Es una conclusión **reportada**, no una medición completa: falta comparar
`aux-weight` 0, 0.5 y 1.0 con el mismo split y seed.

## Lectura

La loss auxiliar es una corrección metodológica razonable, pero no alcanza por
sí sola: con ~1000 imágenes únicas, el problema de fondo es la falta de datos y
de features preentrenados. Por eso E3 se complementa con E4.

## Límites

- No hay runs comparando los valores de `--aux-weight`.
- No hay métricas de la rama propia (`vit_logit`) separadas de las del logit
  final.
- No hay evidencia de que la loss auxiliar haya resuelto el colapso; solo de que
  el atajo queda bloqueado en teoría.

## Artefactos

Ninguno conservado en el repo. El flag y la lógica están en `src/train.py` y
`src/model.py`.

## Reproducción

```bash
# con loss auxiliar (default)
python src/train.py ... --aux-weight 0.5

# sin loss auxiliar: debería reproducir el colapso de E2
python src/train.py ... --aux-weight 0

# sin prior residual
python src/train.py ... --no-residual
```

Para que sea un experimento completo hay que fijar el mismo manifest, split,
seed y backbone en las tres corridas.
