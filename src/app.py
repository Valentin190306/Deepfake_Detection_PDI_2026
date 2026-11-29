"""app.py - Demo web del detector (Gradio).

Subís una foto y devuelve la probabilidad del clasificador, el veredicto y los
mapas de TruFor. Usa exactamente el mismo pipeline que predict.py.

    python src/app.py                       # http://localhost:7860
    python src/app.py --share               # link público temporal de Gradio

Para exponerlo con un link fijo (ngrok), ver docs/predict.md.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect import IMG_EXT
from predict import DEFAULT_CKPT, DEFAULT_META, load_predictor, predict_image, verdict

DISCLAIMER = ("Una probabilidad baja no demuestra que la foto sea auténtica, ni una alta que "
              "esté manipulada: es una señal, no un veredicto.")


def colorize(x: np.ndarray, cmap: str) -> np.ndarray:
    """Mapa en [0, 1] -> RGB uint8 con un colormap de matplotlib."""
    import matplotlib
    rgb = matplotlib.colormaps[cmap](np.clip(x, 0, 1))[..., :3]
    return (rgb * 255).round().astype(np.uint8)


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    blend = (1 - alpha) * rgb.astype(np.float32) + alpha * colorize(heat, "RdBu_r")
    return blend.round().astype(np.uint8)


def build_app(p, examples: list[str]):
    import gradio as gr

    def run(path):
        if path is None:
            raise gr.Error("Subí una imagen primero.")
        t0 = time.time()
        try:
            r = predict_image(p, path)
        except Exception as e:
            raise gr.Error(f"No pude procesar la imagen: {e}")
        dt = time.time() - t0
        v = verdict(r["prob"], p.thr)
        icon = "🔴" if v == "MANIPULADA" else "🟢"
        summary = (f"## {icon} {v}\n\n"
                   f"| | |\n|---|---|\n"
                   f"| Probabilidad del modelo | **{r['prob']:.3f}** |\n"
                   f"| Umbral | {p.thr:.3f} |\n"
                   f"| Score de TruFor (referencia) | {r['score']:.3f} |\n"
                   f"| Tiempo | {dt:.1f} s |")
        return (summary, overlay(r["rgb"], r["heat"]),
                colorize(r["heat"], "RdBu_r"), colorize(r["conf"], "viridis"))

    with gr.Blocks(title="Detector de manipulación de imágenes") as demo:
        gr.Markdown("# Detector de manipulación de imágenes\n"
                    "TruFor + clasificador entrenado. Subí una foto (o elegí un ejemplo) y "
                    "tocá **Analizar**.")
        with gr.Row():
            with gr.Column():
                # filepath + image_mode=None: Gradio entrega el archivo subido tal cual,
                # sin re-encodear ni rotar por EXIF. Importa: TruFor mira huellas de
                # bajo nivel (ruido, compresión) que un re-encode cambiaría.
                inp = gr.Image(type="filepath", image_mode=None, label="Imagen",
                               sources=["upload", "clipboard"])
                btn = gr.Button("Analizar", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=inp, label="Ejemplos")
            with gr.Column():
                out_md = gr.Markdown()
                out_ov = gr.Image(label="Overlay (rojo = posible manipulación)")
        with gr.Row():
            out_heat = gr.Image(label="Mapa de manipulación (TruFor)")
            out_conf = gr.Image(label="Confianza (TruFor)")
        gr.Markdown(f"*{DISCLAIMER}*")

        # concurrency_limit=1: la GPU procesa de a una imagen, el resto espera en cola.
        btn.click(run, inputs=inp, outputs=[out_md, out_ov, out_heat, out_conf],
                  concurrency_limit=1)
    return demo


def main():
    ap = argparse.ArgumentParser(description="Demo web: TruFor + clasificador")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--cache-meta", default=DEFAULT_META,
                    help="_meta.json del cache con el que se entrenó el checkpoint")
    ap.add_argument("--threshold", type=float, default=None,
                    help="por defecto, el elegido en validación y guardado en el checkpoint")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--examples", default="pruebas",
                    help="carpeta con imágenes de ejemplo (solo las del primer nivel)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 alcanza para ngrok; 0.0.0.0 para verla desde la red local")
    ap.add_argument("--share", action="store_true", help="link público temporal de Gradio")
    a = ap.parse_args()

    p = load_predictor(a.ckpt, a.cache_meta, a.device, a.threshold)
    print(p.describe())

    ex_dir = Path(a.examples)
    examples = sorted(str(f) for f in ex_dir.iterdir()
                      if f.is_file() and f.suffix.lower() in IMG_EXT) if ex_dir.is_dir() else []

    demo = build_app(p, examples)
    demo.queue(max_size=32).launch(server_name=a.host, server_port=a.port, share=a.share,
                                   max_file_size="25mb")


if __name__ == "__main__":
    main()
