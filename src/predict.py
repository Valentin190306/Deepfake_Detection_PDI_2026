"""predict.py - Probar el clasificador entrenado con imágenes propias (local).

Es la versión de línea de comandos de la última celda de
notebooks/train_colab.ipynb: corre el pipeline completo sobre cada imagen,

    imagen -> variante -> TruFor -> normalización a S px -> clasificador

y muestra el score de TruFor (referencia), la probabilidad del modelo (la
decisión, con el umbral elegido en validación) y el veredicto.

La entrada tiene que ser idéntica a la del entrenamiento, así que variante,
tamaño, max_side y modos de mapa se leen del `_meta.json` del cache con el que
se entrenó (--cache-meta), no se adivinan.

La lógica está separada del CLI para reutilizarla (app.py, la demo web):

    p = load_predictor(ckpt, cache_meta)     # carga todo una vez
    r = predict_image(p, "foto.jpg")         # dict con prob, score y mapas

Uso:
    python src/predict.py pruebas/
    python src/predict.py mis_fotos/ --ckpt runs/swin_full/best.pt --viz --out runs/prediccion
    python src/predict.py foto.jpg --csv runs/prediccion/resultados.csv

Una probabilidad baja no demuestra que la foto sea auténtica, ni una alta que
esté manipulada: es una señal, no un veredicto.
"""
import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import CHANNELS, MEAN, STD          # misma normalización que el dataset
from detect import analyze, collect_images, load_model
from maps import normalize_maps, resize_rgb, to_uint8
from model import build_model
from preprocess import apply_variant
from preprocess import max_side as limit_side

DEFAULT_CKPT = "runs/swin_full/best.pt"
DEFAULT_META = "cache/imd/raw__s384__ms1000/_meta.json"


@dataclass
class Predictor:
    """Todo lo que hace falta para predecir, cargado una sola vez."""
    model: torch.nn.Module
    trufor: torch.nn.Module
    trufor_weights: Path
    device: torch.device
    size: int                 # S: lado de los mapas y del RGB que ve el clasificador
    variant: str
    max_side: int             # 0 = sin límite
    heat_mode: str
    conf_mode: str
    channels: str             # "maps+rgb" o "maps"
    thr: float
    ckpt: Path
    epoch: int | None
    thr_trufor: float         # umbral propio del score de TruFor (veredicto aparte)
    thr_trufor_src: str       # de dónde salió: "checkpoint", "--trufor-threshold" o "default"
    uses_score: bool          # si el score de TruFor entra a la probabilidad del modelo

    def describe(self) -> str:
        score = ("el score de TruFor entra al modelo" if self.uses_score
                 else "probabilidad sólo del clasificador")
        return (f"checkpoint {self.ckpt} (época {self.epoch}) | TruFor {self.trufor_weights.name} | "
                f"{self.size}px | variante {self.variant} | max_side {self.max_side or '-'} | "
                f"canales={self.channels} | umbral {self.thr:.3f} | "
                f"umbral TruFor {self.thr_trufor:.3f} ({self.thr_trufor_src}) | {score} | "
                f"{self.device}")


def verdict(prob: float, thr: float) -> str:
    return "MANIPULADA" if prob >= thr else "auténtica"


def verdicts(p: "Predictor", r: dict) -> tuple[str, str, bool]:
    """(veredicto del modelo, veredicto de TruFor, coinciden)."""
    vm, vt = verdict(r["prob"], p.thr), verdict(r["score"], p.thr_trufor)
    return vm, vt, vm == vt


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_predictor(ckpt=DEFAULT_CKPT, cache_meta=DEFAULT_META, device="auto",
                   threshold: float | None = None,
                   trufor_threshold: float | None = None) -> Predictor:
    """Carga clasificador + TruFor y lee la configuración de entrada del cache.

    `threshold=None` usa el umbral elegido en validación (guardado en el ckpt).
    `trufor_threshold=None` usa el umbral de TruFor guardado en el ckpt; los
    checkpoints anteriores a ese cambio no lo tienen y se usa 0.5.
    """
    ckpt, cache_meta = Path(ckpt), Path(cache_meta)
    for f in (ckpt, cache_meta):
        if not f.exists():
            raise SystemExit(f"No existe {f}")
    device = resolve_device(device) if isinstance(device, str) else device

    meta = json.loads(cache_meta.read_text())
    S = int(meta["map_size"])

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["pretrained"] = False                      # los pesos ya están en el ckpt
    if int(cfg.get("img_size", S)) != S:
        raise SystemExit(f"El checkpoint espera {cfg['img_size']} px y el cache es de {S} px: "
                         "revisá --cache-meta")
    model = build_model(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])

    if trufor_threshold is not None:
        thr_t, thr_t_src = float(trufor_threshold), "--trufor-threshold"
    elif "thr_trufor" in ck:
        thr_t, thr_t_src = float(ck["thr_trufor"]), "checkpoint"
    else:
        thr_t, thr_t_src = 0.5, "default"

    trufor, weights = load_model(device)
    return Predictor(
        model=model, trufor=trufor, trufor_weights=weights, device=device, size=S,
        variant=meta["variant"], max_side=int(meta.get("max_side") or 0),
        heat_mode=meta["heat_mode"], conf_mode=meta["conf_mode"],
        channels="maps+rgb" if cfg["in_chans"] == 5 else "maps",
        thr=threshold if threshold is not None else float(ck.get("thr", 0.5)),
        ckpt=ckpt, epoch=ck.get("epoch"),
        thr_trufor=thr_t, thr_trufor_src=thr_t_src,
        uses_score=bool(cfg.get("use_score", True) or cfg.get("residual", True)),
    )


@torch.no_grad()
def predict_array(p: Predictor, arr: np.ndarray) -> dict:
    """RGB uint8 HxWx3 -> probabilidad del modelo + mapas a S px (igual que extract_maps.py)."""
    arr = apply_variant(arr, p.variant)
    if p.max_side:
        arr = limit_side(arr, p.max_side)
    t = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float) / 256.0
    score, heat, conf = analyze(p.trufor, t.unsqueeze(0), p.device)

    S = p.size
    m = normalize_maps(heat, conf, S, p.heat_mode, p.conf_mode)
    # Se pasa por uint8 igual que el cache: la entrada queda byte a byte igual.
    u8 = np.concatenate([resize_rgb(arr, S).transpose(2, 0, 1),
                         to_uint8(m[0])[None], to_uint8(m[1])[None]], 0)
    x = torch.from_numpy(u8).float() / 255.0
    c0, c1 = CHANNELS[p.channels]
    x = torch.cat([(x[:3] - MEAN) / STD, x[3:]], 0)[c0:c1].unsqueeze(0)
    prob = torch.sigmoid(p.model(x.to(p.device), torch.tensor([score], device=p.device))).item()
    if p.device.type == "cuda":
        torch.cuda.empty_cache()                     # fotos grandes: liberar entre imágenes
    return dict(prob=prob, score=score, rgb=u8[:3].transpose(1, 2, 0), heat=m[0], conf=m[1])


def predict_image(p: Predictor, path) -> dict:
    """Abre la imagen igual que en el entrenamiento (RGB, sin rotar por EXIF) y predice."""
    return predict_array(p, np.array(Image.open(path).convert("RGB")))


def make_figure(r: dict, p: Predictor, title: str = ""):
    """Figura de 4 paneles: imagen | mapa de manipulación | confianza | overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v, vt, agree = verdicts(p, r)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.5))
    ax[0].imshow(r["rgb"])
    ax[0].set_title(title[:40], fontsize=9)
    ax[1].imshow(r["heat"], cmap="RdBu_r", vmin=0, vmax=1)
    ax[1].set_title("mapa de manipulación")
    ax[2].imshow(r["conf"], cmap="viridis", vmin=0, vmax=1)
    ax[2].set_title("confianza")
    ax[3].imshow(r["rgb"])
    ax[3].imshow(r["heat"], cmap="RdBu_r", vmin=0, vmax=1, alpha=0.45)
    ax[3].set_title(f"overlay | modelo {r['prob']:.3f} ({v})")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"modelo {r['prob']:.3f} → {v}  |  TruFor {r['score']:.3f} → {vt}  |  "
                 f"{'coinciden' if agree else 'NO coinciden'}", fontsize=12)
    fig.tight_layout()
    return fig


def save_fig(path: Path, r: dict, p: Predictor):
    import matplotlib.pyplot as plt

    fig = make_figure(r, p, r["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="TruFor + clasificador sobre imágenes propias")
    ap.add_argument("input", help="imagen, carpeta (recursiva) o glob")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--cache-meta", default=DEFAULT_META,
                    help="_meta.json del cache con el que se entrenó el checkpoint")
    ap.add_argument("--threshold", type=float, default=None,
                    help="por defecto, el elegido en validación y guardado en el checkpoint")
    ap.add_argument("--trufor-threshold", type=float, default=None,
                    help="umbral del score de TruFor para su veredicto aparte; por defecto, "
                         "el guardado en el checkpoint (o 0.5 si no tiene)")
    ap.add_argument("--out", default="runs/prediccion", help="carpeta para las figuras (--viz)")
    ap.add_argument("--viz", action="store_true", help="guardar un PNG con los mapas por imagen")
    ap.add_argument("--csv", default=None, help="guardar los resultados en este .csv")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()

    paths = collect_images(a.input)
    root = Path(a.input) if Path(a.input).is_dir() else None
    if not paths:
        raise SystemExit(f"No encontré imágenes en {a.input}")

    p = load_predictor(a.ckpt, a.cache_meta, a.device, a.threshold, a.trufor_threshold)
    print(p.describe())

    results = []
    for path in paths:
        try:
            r = predict_image(p, path)
        except Exception as e:                      # una imagen rota no corta el resto
            print(f"  {path}: error ({e})")
            continue
        r["name"] = str(path.relative_to(root)) if root else path.name
        r["path"] = str(path)
        results.append(r)

    results.sort(key=lambda r: -r["prob"])
    width = max(34, min(60, max(len(r["name"]) for r in results) + 2)) if results else 34
    print(f"\n{'archivo':<{width}}{'modelo':>8}  {'veredicto':<12}{'TruFor':>8}  "
          f"{'veredicto':<12}coinciden")
    for r in results:
        vm, vt, agree = verdicts(p, r)
        print(f"{r['name'][:width - 2]:<{width}}{r['prob']:>8.3f}  {vm:<12}{r['score']:>8.3f}  "
              f"{vt:<12}{'sí' if agree else 'NO'}")
    n_dis = sum(not verdicts(p, r)[2] for r in results)
    print(f"\n{n_dis} de {len(results)} imágenes con veredictos distintos")

    if a.viz:
        out = Path(a.out)
        for r in results:
            save_fig(out / Path(r["name"]).with_suffix(".png"), r, p)
        print(f"\nfiguras en {out}/")

    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        lab = lambda v: "manipulada" if v == "MANIPULADA" else "autentica"
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "prob", "verdict", "threshold",
                        "trufor_score", "trufor_verdict", "trufor_threshold", "agree"])
            for r in results:
                vm, vt, agree = verdicts(p, r)
                w.writerow([r["path"], f"{r['prob']:.4f}", lab(vm), f"{p.thr:.4f}",
                            f"{r['score']:.4f}", lab(vt), f"{p.thr_trufor:.4f}", int(agree)])
        print(f"resultados en {a.csv}")


if __name__ == "__main__":
    main()
