# Documentación del proyecto

Este directorio reúne la documentación que no entra en el README principal. El
README queda como puerta de entrada; acá está el detalle.

## Pipeline

Guía del flujo actual, etapa por etapa:

- [Pipeline: mapa general](pipeline/README.md)
- [Diagrama del pipeline](pipeline/diagram.md)
- [1. Datos y manifests](pipeline/data.md)
- [2. TruFor, mapas y cache](pipeline/trufor.md)
- [3. Entrenamiento](pipeline/training.md)
- [4. Evaluación](pipeline/evaluation.md)
- [5. Inferencia](pipeline/inference.md)
- [Flujo completo en Colab](pipeline/colab.md)
- [Pipelines históricos](pipeline/legacy.md)

Si es la primera vez que ves el repo, el orden recomendado es: mapa general →
datos → TruFor → entrenamiento → evaluación.

## Glosario

- [Glosario de términos de machine learning](glossary.md): loss, logit, prior,
  residual, AUC, balanced accuracy, fine-tuning y el vocabulario del proyecto.

## Experimentos

- [Índice de experimentos](experiments/README.md)
- [Plantilla para una ficha nueva](experiments/_template.md)
- [Qué falta: ablaciones y huecos de evidencia](experiments/README.md#qué-falta)

Cada ficha declara qué evidencia existe y qué se puede reproducir. La regla es no
inventar números: si no hay artefactos, se escribe **“reportado, no
reproducible”**.

## Resultados y figuras

- [Figuras conservadas](results/README.md)

## Convenciones

- La documentación está en español.
- Los enlaces son relativos, para que funcionen en GitHub y en un clon local.
- Los comandos asumen que se ejecutan desde la raíz del repositorio.
- Los paths de ejemplo usan `data/`, `cache/`, `packed/` y `runs/`, que están en
  `.gitignore`.
