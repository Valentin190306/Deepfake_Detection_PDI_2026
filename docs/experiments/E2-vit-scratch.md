# E2 — ViT desde cero + prior residual de TruFor

| Campo | Valor |
|---|---|
| **Estado** | Reportado |
| **Fecha** | No registrada; commits de octubre/noviembre de 2026 |
| **Commit / rama** | `5510f48` (ViT desde cero); conclusión en `ee3c8ff`; `main` |
| **Evidencia** | Mensaje de `ee3c8ff`; [`docs/pipeline/training.md`](../pipeline/training.md) y advertencia 7 del README; `src/model.py` |
| **Datos** | IMD2020 con `--pairs balanced` (~1000 imágenes únicas) |
| **Configuración** | ViT chico desde cero, 5 canales, `dim=384`, `depth=8`, `heads=6`, ~15M params |
| **Comando** | `python src/train.py ... --backbone scratch` |

## Hipótesis

Un ViT chico entrenado desde cero, alimentado con la imagen y los mapas de
TruFor, podía aprender a detectar manipulaciones mejor que el score global de
TruFor. El prior residual buscaba arrancar cerca del baseline y solo aprender una
corrección.

## Qué se hizo

Se entrenó un ViT desde cero sobre 5 canales: RGB + mapa de manipulación +
mapa de confianza. El score global de TruFor entraba como token extra y el
logit final era:

```text
logit_final = vit_logit + alpha · logit(score_TruFor)
```

Con `alpha=1`, el prior de TruFor entra con peso completo desde el inicio. La idea
era que el ViT aportara una corrección sobre ese baseline.

## Resultado

El ViT **colapsó a calibrar el score de TruFor**:

- `alpha ≈ 1`.
- Spearman **−0.96** contra el score de TruFor.
- AUC **idéntico al baseline** de TruFor.

En otras palabras: no aprendió a detectar; aprendió a copiar o atenuar el score
que ya le dábamos. La rama propia quedó prácticamente en cero y el residual hizo
todo el trabajo.

## Lectura

El prior residual era una salida trivial: con pocos datos, el modelo prefiere
explotar el score de TruFor antes que aprender de los mapas. Eso motivó dos
cambios:

1. La loss auxiliar (E3), para supervisar también la rama propia.
2. El backbone preentrenado (E4), para no aprender features desde cero con
   ~1000 imágenes.

## Límites

- No quedaron `log.csv`, `metrics.json`, `predictions.csv` ni checkpoint.
- Los números están en el mensaje del commit y en el README, no en un artefacto
  verificable.
- No se registró el seed ni la configuración exacta de la corrida.

## Figuras

Las dos figuras conservadas en `docs/results/` muestran el pipeline
TruFor → mapas → ViT, pero **no hay metadatos de la corrida**. No deben usarse
como evidencia cuantitativa de E2.

![ViT sobre imagen auténtica](../results/vit_scratch_authentic.png)

![ViT sobre imagen manipulada](../results/vit_scratch_tampered.png)

## Artefactos

Ninguno conservado en el repo. El código del ViT sigue en `src/model.py` como
`--backbone scratch` (control).

## Reproducción

El código existe en `main`, pero sin los datos y el split originales no se puede
reproducir el número exacto. El comando base es:

```bash
python src/train.py --manifest data/manifest_all.csv \
    --backbone scratch --out runs/scratch
```

Para reproducir el colapso habría que usar `--aux-weight 0`; para la ablación
sin prior, `--no-score --no-residual`.
