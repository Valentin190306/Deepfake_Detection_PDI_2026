"""predict.py - Probar el clasificador entrenado con imágenes propias (local).

Es la versión de línea de comandos de la última celda de
notebooks/train_colab.ipynb: corre el pipeline completo sobre cada imagen,

    imagen -> variante -> TruFor -> normalización a S px -> clasificador

y muestra el score de TruFor (referencia), la probabilidad del modelo (la
decisión, con el umbral elegido en validación) y el veredicto.

La entrada tiene que ser idéntica a la del entrenamiento, así que variante,
tamaño, max_side y modos de mapa se leen del `_meta.json` del cache con el que
se entrenó (--cache-meta), no se adivinan.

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


def save_fig(path: Path, r: dict, thr: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verdict = "MANIPULADA" if r["prob"] >= thr else "auténtica"
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.5))
    ax[0].imshow(r["rgb"])
    ax[0].set_title(r["name"][:40], fontsize=9)
    ax[1].imshow(r["heat"], cmap="RdBu_r", vmin=0, vmax=1)
    ax[1].set_title("mapa de manipulación")
    ax[2].imshow(r["conf"], cmap="viridis", vmin=0, vmax=1)
    ax[2].set_title("confianza")
    ax[3].imshow(r["rgb"])
    ax[3].imshow(r["heat"], cmap="RdBu_r", vmin=0, vmax=1, alpha=0.45)
    ax[3].set_title(f"overlay | modelo {r['prob']:.3f} ({verdict})")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"TruFor {r['score']:.3f}  |  modelo {r['prob']:.3f}  →  {verdict}", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="TruFor + clasificador sobre imágenes propias")
    ap.add_argument("input", help="imagen, carpeta (recursiva) o glob")
    ap.add_argument("--ckpt", default="runs/swin_full/best.pt")
    ap.add_argument("--cache-meta", default="cache/imd/raw__s384__ms1000/_meta.json",
                    help="_meta.json del cache con el que se entrenó el checkpoint")
    ap.add_argument("--threshold", type=float, default=None,
                    help="por defecto, el elegido en validación y guardado en el checkpoint")
    ap.add_argument("--out", default="runs/prediccion", help="carpeta para las figuras (--viz)")
    ap.add_argument("--viz", action="store_true", help="guardar un PNG con los mapas por imagen")
    ap.add_argument("--csv", default=None, help="guardar los resultados en este .csv")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()

    paths = collect_images(a.input)
    root = Path(a.input) if Path(a.input).is_dir() else None
    if not paths:
        raise SystemExit(f"No encontré imágenes en {a.input}")
    for f in (a.ckpt, a.cache_meta):
        if not Path(f).exists():
            raise SystemExit(f"No existe {f}")

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if a.device == "auto" else a.device)

    meta = json.loads(Path(a.cache_meta).read_text())
    S = int(meta["map_size"])
    variant, heat_mode, conf_mode = meta["variant"], meta["heat_mode"], meta["conf_mode"]
    max_side_used = int(meta.get("max_side") or 0)

    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["pretrained"] = False                      # los pesos ya están en el ckpt
    if int(cfg.get("img_size", S)) != S:
        raise SystemExit(f"El checkpoint espera {cfg['img_size']} px y el cache es de {S} px: "
                         "revisá --cache-meta")
    model = build_model(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    channels = "maps+rgb" if cfg["in_chans"] == 5 else "maps"
    c0, c1 = CHANNELS[channels]
    thr = a.threshold if a.threshold is not None else float(ck.get("thr", 0.5))
    trufor, weights = load_model(device)
    print(f"checkpoint {a.ckpt} (época {ck.get('epoch')}) | TruFor {weights.name} | {S}px | "
          f"variante {variant} | max_side {max_side_used or '-'} | canales={channels} | "
          f"umbral {thr:.3f} | {device}")

    @torch.no_grad()
    def predict_one(path: Path) -> dict:
        """imagen -> probabilidad del modelo + mapas a S px (igual que extract_maps.py)."""
        arr = apply_variant(np.array(Image.open(path).convert("RGB")), variant)
        if max_side_used:
            arr = limit_side(arr, max_side_used)
        t = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float) / 256.0
        score, heat, conf = analyze(trufor, t.unsqueeze(0), device)

        m = normalize_maps(heat, conf, S, heat_mode, conf_mode)
        # Se pasa por uint8 igual que el cache: la entrada queda byte a byte igual.
        u8 = np.concatenate([resize_rgb(arr, S).transpose(2, 0, 1),
                             to_uint8(m[0])[None], to_uint8(m[1])[None]], 0)
        x = torch.from_numpy(u8).float() / 255.0
        x = torch.cat([(x[:3] - MEAN) / STD, x[3:]], 0)[c0:c1].unsqueeze(0)
        prob = torch.sigmoid(model(x.to(device), torch.tensor([score], device=device))).item()
        name = str(path.relative_to(root)) if root else path.name
        return dict(name=name, path=str(path), prob=prob, score=score,
                    rgb=u8[:3].transpose(1, 2, 0), heat=m[0], conf=m[1])

    results = []
    for p in paths:
        try:
            results.append(predict_one(p))
        except Exception as e:                      # una imagen rota no corta el resto
            print(f"  {p}: error ({e})")
            continue
        if device.type == "cuda":
            torch.cuda.empty_cache()                 # fotos grandes: liberar entre imágenes

    results.sort(key=lambda r: -r["prob"])
    width = max(34, min(60, max(len(r["name"]) for r in results) + 2)) if results else 34
    print(f"\n{'archivo':<{width}}{'TruFor':>8}{'modelo':>8}   veredicto")
    for r in results:
        verdict = "MANIPULADA" if r["prob"] >= thr else "auténtica"
        print(f"{r['name'][:width - 2]:<{width}}{r['score']:>8.3f}{r['prob']:>8.3f}   {verdict}")

    if a.viz:
        out = Path(a.out)
        for r in results:
            save_fig(out / Path(r["name"]).with_suffix(".png"), r, thr)
        print(f"\nfiguras en {out}/")

    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "trufor_score", "prob", "verdict", "threshold"])
            for r in results:
                w.writerow([r["path"], f"{r['score']:.4f}", f"{r['prob']:.4f}",
                            "manipulada" if r["prob"] >= thr else "autentica", f"{thr:.4f}"])
        print(f"resultados en {a.csv}")


if __name__ == "__main__":
    main()
