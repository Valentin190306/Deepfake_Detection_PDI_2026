"""app.py - Demo web del detector (Gradio).

Subís una foto y devuelve la probabilidad del clasificador, el veredicto y los
mapas de TruFor. Usa exactamente el mismo pipeline que predict.py.

    python src/app.py                       # http://localhost:7860
    python src/app.py --share               # link público temporal de Gradio
    python src/app.py --auth                # pide login; imprime la contraseña generada

Para exponerlo con un link fijo (ngrok), ver docs/predict.md.
"""
import argparse
import hashlib
import secrets
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect import IMG_EXT
from predict import DEFAULT_CKPT, DEFAULT_META, load_predictor, predict_image, verdicts

DISCLAIMER = ("Una probabilidad baja no demuestra que la foto sea auténtica, ni una alta que "
              "esté manipulada: es una señal, no un veredicto.")

IMG_H = 380   # alto máximo (px) de los paneles de imagen y overlay
MAP_H = 300   # alto máximo de los dos mapas

# Veredicto como "badge" con fuente explícita: el título markdown de Gradio usa
# una fuente con la que algunas mayúsculas (las A) se veían más chicas.
VERDICT_HTML = (
    '<div style="display:inline-block; padding:0.3em 0.9em; border-radius:0.4em; '
    'background:{color}; color:#fff; font-family:system-ui, -apple-system, \'Segoe UI\', '
    'Roboto, Helvetica, Arial, sans-serif; font-size:1.8rem; font-weight:700; '
    'line-height:1.2; letter-spacing:0.05em; font-variant:normal; '
    'font-feature-settings:normal; text-transform:none;">{text}</div>'
)
# Galerías de ejemplos: alto según el contenido (por defecto Gradio reserva un
# alto fijo y queda espacio vacío) y el nombre completo del archivo, en varias
# líneas si hace falta, en vez de cortarlo con "…".
GALLERY_CSS = """
.ex-gallery .grid-wrap { height: auto !important; min-height: 0 !important; max-height: none !important; }
.ex-gallery .caption-label {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: anywhere; max-width: calc(100% - 8px) !important; font-size: 11px; line-height: 1.2;
}
"""

FONT_CSS = ("font-family:system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, "
            "sans-serif; font-feature-settings:normal;")


# Subcarpetas de --examples con la etiqueta conocida de cada imagen.
LABEL_DIRS = {"autenticas": "AUTÉNTICA", "manipuladas": "MANIPULADA"}


def list_images(d: Path) -> list[str]:
    if not d.is_dir():
        return []
    return sorted(str(f) for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT)


def file_hash(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def load_examples(root: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Ejemplos por grupo + {hash del archivo: etiqueta conocida}.

    Con subcarpetas autenticas/ y manipuladas/, cada imagen queda etiquetada.
    Si no están, se usan las imágenes sueltas de la carpeta, sin etiqueta.
    La etiqueta se reconoce por el contenido (hash), no por la ruta: Gradio copia
    los ejemplos a su cache, y así también funciona si alguien sube el mismo archivo.
    """
    groups, truth = {}, {}
    for sub, label in LABEL_DIRS.items():
        files = list_images(root / sub)
        if files:
            groups[f"Ejemplos: imágenes {sub.replace('autenticas', 'auténticas')}"] = files
            truth.update({file_hash(f): label for f in files})
    if not groups and list_images(root):
        groups["Ejemplos"] = list_images(root)
    return groups, truth


def generate_password(n: int = 8) -> str:
    """Contraseña corta y fácil de tipear en un celular (sin 0/o, 1/l/i)."""
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
    return "".join(secrets.choice(alphabet) for _ in range(n))


def colorize(x: np.ndarray, cmap: str) -> np.ndarray:
    """Mapa en [0, 1] -> RGB uint8 con un colormap de matplotlib."""
    import matplotlib
    rgb = matplotlib.colormaps[cmap](np.clip(x, 0, 1))[..., :3]
    return (rgb * 255).round().astype(np.uint8)


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    blend = (1 - alpha) * rgb.astype(np.float32) + alpha * colorize(heat, "RdBu_r")
    return blend.round().astype(np.uint8)


def agreement_html(trufor_v: str, agree: bool) -> str:
    """Veredicto de TruFor por separado y si coincide con el del modelo."""
    if agree:
        msg = ('<span style="color:#2e7d32; font-weight:600;">✓ TruFor coincide</span>')
    else:
        msg = ('<span style="color:#ef6c00; font-weight:600;">⚠ TruFor no coincide: '
               'el resultado es dudoso</span>')
    return (f'<div style="margin-top:0.6em; font-size:1.05rem; {FONT_CSS}">TruFor solo: '
            f'<b>{trufor_v.upper()}</b> &nbsp;·&nbsp; {msg}</div>')


def truth_html(known: str, predicted: str) -> str:
    ok = known == predicted
    mark = ("✓ el modelo acertó", "#2e7d32") if ok else ("✗ el modelo se equivocó", "#c62828")
    return (f'<div style="margin-top:0.6em; font-size:1.05rem; {FONT_CSS}">Etiqueta real: '
            f'<b>{known}</b> &nbsp;·&nbsp; <span style="color:{mark[1]}; font-weight:600;">'
            f'{mark[0]}</span></div>')


def build_app(p, examples: dict[str, list[str]], truth: dict[str, str]):
    import gradio as gr

    model_name = getattr(p.model, "backbone_name", "clasificador")
    if p.uses_score:
        model_name += ", usa el score de TruFor"

    def pick_from(files: list[str]):
        """Click en una miniatura -> carga ese archivo (el original) como entrada."""
        def pick(evt: gr.SelectData):
            return files[evt.index]
        return pick

    def run(path):
        if path is None:
            raise gr.Error("Subí una imagen primero.")
        t0 = time.time()
        try:
            r = predict_image(p, path)
        except Exception as e:
            raise gr.Error(f"No pude procesar la imagen: {e}")
        dt = time.time() - t0
        v, vt, agree = verdicts(p, r)
        v = v.upper()
        color = "#c62828" if v == "MANIPULADA" else "#2e7d32"
        badge = VERDICT_HTML.format(color=color, text=v)
        badge += agreement_html(vt, agree)
        known = truth.get(file_hash(path)) if truth else None
        if known:
            badge += truth_html(known, v)
        summary = (f"| | Score | Umbral | Veredicto |\n|---|---|---|---|\n"
                   f"| Modelo ({model_name}) | **{r['prob']:.3f}** | {p.thr:.3f} | {v.lower()} |\n"
                   f"| TruFor | **{r['score']:.3f}** | {p.thr_trufor:.3f} | {vt.lower()} |\n\n"
                   f"Tiempo: {dt:.1f} s")
        return (badge, summary, overlay(r["rgb"], r["heat"]),
                colorize(r["heat"], "RdBu_r"), colorize(r["conf"], "viridis"))

    with gr.Blocks(title="Detector de manipulación de inpainting") as demo:
        gr.Markdown("# Detector de manipulación de inpainting")
                    # "TruFor + clasificador entrenado. Subí una foto (o elegí un ejemplo) y "
                    # "tocá **Analizar**.")
        with gr.Row():
            with gr.Column():
                # filepath + image_mode=None: Gradio entrega el archivo subido tal cual,
                # sin re-encodear ni rotar por EXIF. Importa: TruFor mira huellas de
                # bajo nivel (ruido, compresión) que un re-encode cambiaría.
                # height fijo: si no, una foto vertical o grande estira el panel y
                # desacomoda toda la página.
                inp = gr.Image(type="filepath", image_mode=None, label="Imagen",
                               sources=["upload", "clipboard"], height=IMG_H)
                btn = gr.Button("Analizar", variant="primary")
                # Galería en vez de gr.Examples: muestra el nombre del archivo
                # (nombre + extensión) debajo de cada miniatura, que da contexto.
                for label, files in examples.items():
                    gal = gr.Gallery(value=[(f, Path(f).name) for f in files], label=label,
                                     columns=4, fit_columns=False, height="auto",
                                     allow_preview=False, object_fit="cover",
                                     interactive=False, elem_classes="ex-gallery")
                    gal.select(pick_from(files), inputs=None, outputs=inp)
            with gr.Column():
                out_badge = gr.HTML()
                out_md = gr.Markdown()
                out_ov = gr.Image(label="Overlay (rojo = posible manipulación)", height=IMG_H)
        with gr.Row():
            out_heat = gr.Image(label="Mapa de manipulación (TruFor)", height=MAP_H)
            out_conf = gr.Image(label="Confianza (TruFor)", height=MAP_H)
        # gr.Markdown(f"*{DISCLAIMER}*")

        # concurrency_limit=1: la GPU procesa de a una imagen, el resto espera en cola.
        btn.click(run, inputs=inp, outputs=[out_badge, out_md, out_ov, out_heat, out_conf],
                  concurrency_limit=1)
    return demo


def main():
    ap = argparse.ArgumentParser(description="Demo web: TruFor + clasificador")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--cache-meta", default=DEFAULT_META,
                    help="_meta.json del cache con el que se entrenó el checkpoint")
    ap.add_argument("--threshold", type=float, default=None,
                    help="por defecto, el elegido en validación y guardado en el checkpoint")
    ap.add_argument("--trufor-threshold", type=float, default=None,
                    help="umbral del score de TruFor para su veredicto aparte; por defecto, "
                         "el guardado en el checkpoint (o 0.5 si no tiene)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--examples", default="ejemplos",
                    help="carpeta de ejemplos: con subcarpetas autenticas/ y manipuladas/ "
                         "quedan etiquetados; si no, usa las imágenes sueltas")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 alcanza para ngrok; 0.0.0.0 para verla desde la red local")
    ap.add_argument("--share", action="store_true", help="link público temporal de Gradio")
    ap.add_argument("--auth", action="store_true",
                    help="pedir usuario y contraseña (usuario 'demo', contraseña generada)")
    ap.add_argument("--password", default=None,
                    help="contraseña fija para --auth, en vez de generar una nueva en cada arranque")
    a = ap.parse_args()

    auth = None
    if a.auth or a.password:
        auth = ("demo", a.password or generate_password())

    p = load_predictor(a.ckpt, a.cache_meta, a.device, a.threshold, a.trufor_threshold)
    print(p.describe())

    examples, truth = load_examples(Path(a.examples))
    print("ejemplos: " + (", ".join(f"{k} ({len(v)})" for k, v in examples.items())
                          or f"ninguno en {a.examples}/"))

    demo = build_app(p, examples, truth)
    if auth:
        print(f"\n  >>> acceso: usuario '{auth[0]}'  contraseña '{auth[1]}' <<<\n", flush=True)
    demo.queue(max_size=32).launch(server_name=a.host, server_port=a.port, share=a.share,
                                   max_file_size="25mb", auth=auth, css=GALLERY_CSS,
                                   auth_message="Demo del detector de manipulación de imágenes")


if __name__ == "__main__":
    main()
