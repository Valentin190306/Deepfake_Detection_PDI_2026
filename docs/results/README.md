# Figuras conservadas

Estas imágenes estaban en `docs/` sin nombre descriptivo. Se renombraron para
que se puedan referenciar desde las fichas de experimentos.

| Archivo | Qué muestra |
|---|---|
| `vit_scratch_authentic.png` | Overlay de TruFor + ViT sobre una imagen auténtica (el rótulo dice `ViT 0.029 (auténtica)`) |
| `vit_scratch_tampered.png` | Overlay de TruFor + ViT sobre una imagen manipulada (el rótulo dice `ViT 0.343 (MANIPULADA)`) |

## Procedencia

No hay metadatos de la corrida: no se sabe con qué checkpoint, seed, variante ni
versión del dataset se generaron. Por el rótulo `ViT`, corresponden a la etapa
del clasificador ViT, no al Swin-T actual. **No usarlas como evidencia
cuantitativa**; sirven como ilustración cualitativa del pipeline
TruFor → mapas → clasificador.

Se referencian desde [E2 — ViT desde cero](../experiments/E2-vit-scratch.md).
