"""Paso 3: entrenar el clasificador sobre los mapas cacheados de TruFor.

Reanudable: guarda last.pt cada época y, si existe, retoma desde ahí. best.pt
son los pesos de la mejor época según AUC de validación. Todo se apoya en el
split por grupo guardado en --splits.

Ejemplo para la T4 de Colab:

    python src/train.py --manifest data/manifest.csv --packed packed/raw__s384 \
        --backbone swin_t --ft partial --out runs/clasificador --epochs 150 --bs 16 --size 384
"""
import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (MapDataset, apply_splits, dedupe_rows, make_splits,
                     pos_weight, read_manifest)
from backbone import BACKBONES, layer_scale, stage_units
from model import build_model, n_params


# --------------------------------------------------------------------------- métricas
def metrics(y_true: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score, roc_auc_score)
    pred = (p >= thr).astype(int)
    out = {
        "acc": accuracy_score(y_true, pred),
        "bal_acc": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc": float("nan"),
        "ap": float("nan"),
    }
    if len(np.unique(y_true)) > 1:
        out["auc"] = roc_auc_score(y_true, p)
        out["ap"] = average_precision_score(y_true, p)
    return out


def best_threshold(y_true: np.ndarray, p: np.ndarray, metric: str = "bal_acc") -> tuple[float, float]:
    """Umbral que maximiza `metric` sobre la validación.

    Por defecto balanced accuracy y no F1: F1 depende de la prevalencia, así que
    con una validación 77/23 el óptimo se corre hacia predecir positivo y marca
    como manipulada casi cualquier foto auténtica. Balanced accuracy pesa igual
    las dos clases, que es lo que se quiere al elegir el punto de operación.
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score
    thrs = np.linspace(0.05, 0.95, 91)
    if metric == "bal_acc":
        scores = [balanced_accuracy_score(y_true, (p >= t).astype(int)) for t in thrs]
    elif metric == "f1":
        scores = [f1_score(y_true, (p >= t).astype(int), zero_division=0) for t in thrs]
    else:
        raise ValueError(f"metric desconocida: {metric}")
    i = int(np.argmax(scores))
    return float(thrs[i]), float(scores[i])


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Predice sobre el loader completo (la validación no se trunca nunca)."""
    model.eval()
    ys, ps = [], []
    for x, y, score in loader:
        logits = model(x.to(device), score.to(device))
        ps.append(torch.sigmoid(logits).float().cpu().numpy())
        ys.append(y.numpy().astype(int))
    return np.concatenate(ys), np.concatenate(ps)


# --------------------------------------------------------------------------- EMA
class EMA:
    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.detach().clone() for k, v in sd.items()}


# --------------------------------------------------------------------------- utilidades
def save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def param_groups(model, wd: float, lr: float, lr_backbone: float,
                 layer_decay: float) -> list[dict]:
    """Tres velocidades de aprendizaje, agrupadas por (rol, lr, weight decay).

    - cabeza (y norma final): `lr`
    - stem inflado: `lr` (sus canales nuevos arrancan en cero y necesitan moverse)
    - backbone: `lr_backbone * layer_decay**(n - etapa)`, así las primeras capas
      se mueven menos y no se destruyen los features genéricos.

    Weight decay sólo en matrices; nada en normas, biases, tokens ni alpha.
    """
    backbone = getattr(model, "backbone", None)
    n_units = len(stage_units(backbone)[1]) if backbone is not None else 0
    stem = getattr(model, "stem_name", None)
    groups: dict[tuple, list] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decay = not (p.ndim < 2 or name.endswith("alpha") or "cls_token" in name
                     or "pos_embed" in name or "relative_position_bias_table" in name)
        if backbone is not None and name.startswith("backbone."):
            if stem and name.startswith(f"backbone.{stem}."):
                kind, rate = "stem", lr
            else:
                scale = layer_scale(name, n_units, layer_decay)
                kind, rate = ("backbone", lr_backbone * scale) if scale is not None else ("head", lr)
        else:
            kind, rate = "head", lr
        groups.setdefault((kind, round(rate, 12), decay), []).append(p)

    out = []
    for (kind, rate, decay), ps in groups.items():
        out.append({"params": ps, "lr": rate, "weight_decay": wd if decay else 0.0,
                    "name": kind})
    return out


def main():
    ap = argparse.ArgumentParser(description="Entrena el clasificador (mapas de TruFor)")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--packed", default="",
                    help="base del .npy empaquetado; si el manifest trae la columna "
                         "`packed`, se usa la de cada fila y esto se ignora")
    ap.add_argument("--splits", default="runs/splits.json")
    ap.add_argument("--out", default="runs/clasificador")
    ap.add_argument("--channels", default="maps+rgb", choices=["maps+rgb", "maps"])
    # arquitectura: backbone preentrenado (default) o el ViT desde cero (control)
    ap.add_argument("--backbone", default="swin_t", choices=["scratch", *BACKBONES],
                    help="backbone preentrenado de timm; 'scratch' es el ViT chico "
                         "desde cero que se usó en la primera versión")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                    help="cargar los pesos de ImageNet (--no-pretrained para ablación)")
    ap.add_argument("--ft", default="full", choices=["linear", "partial", "full"],
                    help="linear: backbone congelado (transfer learning); partial: "
                         "últimas etapas/bloques; full: todo con lr más bajo")
    ap.add_argument("--unfreeze-blocks", type=int, default=0,
                    help="cuántas etapas/bloques descongelar con --ft partial "
                         "(0 = automático: 1 etapa, o 4 bloques en un ViT)")
    ap.add_argument("--size", type=int, default=384)
    # arquitectura del ViT desde cero (sólo con --backbone scratch)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--attn-drop", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0,
                    help="dropout; con backbone preentrenado 0-0.1 alcanza "
                         "(para --backbone scratch, 0.15 es lo probado)")
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--no-score", action="store_true",
                    help="no pasar el score global como token (el prior residual sigue activo)")
    ap.add_argument("--no-residual", action="store_true", help="no partir del baseline de TruFor")
    # optimización
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="lr de la cabeza y del stem; con --ft linear conviene subirlo "
                         "(1e-3) porque sólo se entrena la cabeza")
    ap.add_argument("--lr-backbone", type=float, default=0.0,
                    help="lr del backbone preentrenado (0 = lr/10)")
    ap.add_argument("--layer-decay", type=float, default=0.75,
                    help="decaimiento del lr por profundidad del backbone en --ft full "
                         "(0 lo apaga)")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--min-lr", type=float, default=0.01, help="fracción del lr al final del coseno")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--pos-weight", default="auto", help="'auto', 'none' o un número")
    ap.add_argument("--aux-weight", type=float, default=0.5,
                    help="peso de la loss auxiliar sobre el logit propio del ViT (sin el "
                         "prior). Evita que la rama colapse a calibrar TruFor; 0 la apaga. "
                         "Sólo aplica con --residual (default)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999, help="0 para desactivar")
    ap.add_argument("--patience", type=int, default=20)
    # ejecución
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.25,
                    help="fracción de grupos para validación (sólo al crear el split; "
                         "si --splits ya existe se respeta el guardado)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resplit", action="store_true", help="regenerar el split aunque exista")
    ap.add_argument("--fresh", action="store_true", help="ignorar last.pt y empezar de cero")
    ap.add_argument("--limit-steps", type=int, default=0,
                    help="cortar el ENTRENAMIENTO de cada época a N pasos (smoke test); "
                         "la validación se mide completa")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp

    # Si se reanuda, los pesos vienen de last.pt: bajar los de ImageNet sería
    # una descarga de ~100 MB que se sobrescribe enseguida.
    out = Path(a.out)
    last = out / "last.pt"
    resume = last.exists() and not a.fresh

    # ---- datos ------------------------------------------------------------
    rows = read_manifest(Path(a.manifest))
    splits_path = Path(a.splits)
    if splits_path.exists() and not a.resplit:
        splits = json.loads(splits_path.read_text())
    else:
        splits = make_splits(rows, val_frac=a.val_frac, seed=a.seed)
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        splits_path.write_text(json.dumps(splits, indent=2))
    train_rows, val_rows = apply_splits(rows, splits)

    # `--pairs balanced` repite la auténtica una vez por variante: en train eso es
    # el punto (cada escena pesa igual), pero en validación la misma foto contaría
    # varias veces y torcería el umbral y las métricas.
    n_val = len(val_rows)
    val_rows = dedupe_rows(val_rows)
    if len(val_rows) != n_val:
        print(f"val: {n_val} filas -> {len(val_rows)} únicas "
              f"(el manifest repite auténticas por escena)")

    in_chans = 5 if a.channels == "maps+rgb" else 2

    ds_kw = dict(packed=a.packed, channels=a.channels)
    train_ds = MapDataset(rows=train_rows, train=True, **ds_kw)
    val_ds = MapDataset(rows=val_rows, train=False, **ds_kw)
    dl = lambda ds, shuffle: DataLoader(
        ds, batch_size=a.bs, shuffle=shuffle, num_workers=a.workers,
        pin_memory=device.type == "cuda", drop_last=shuffle and len(ds) > a.bs,
        persistent_workers=a.workers > 0)
    train_dl, val_dl = dl(train_ds, True), dl(val_ds, False)

    # el tamaño tiene que coincidir con TODOS los caches usados (puede haber más
    # de uno si el manifest mezcla datasets)
    bad = {b: s for b, s in val_ds.sizes.items() if s != a.size}
    if bad:
        detail = ", ".join(f"{Path(b).name}={s}px" for b, s in bad.items())
        sys.exit(f"El cache está empaquetado a {detail} pero --size es {a.size}. "
                 f"Usá el tamaño del cache o regeneralo.")
    print(f"train={len(train_ds)} val={len(val_ds)} | {train_ds.summary()} "
          f"| canales={a.channels} | device={device} amp={amp}")
    if "dataset" in (train_rows[0] if train_rows else {}):
        by = {}
        for r in train_ds.rows:
            d = r.get("dataset", "?")
            by.setdefault(d, [0, 0])
            by[d][0] += 1
            by[d][1] += r["label"]
        print("train por dataset: " + " | ".join(
            f"{d}: {n} filas ({p} pos)" for d, (n, p) in sorted(by.items())))

    # baseline: qué AUC tiene el score de TruFor sobre esta misma validación
    val_y = np.array([r["label"] for r in val_ds.rows])
    base = metrics(val_y, val_ds.scores)
    # Umbral propio de TruFor, elegido igual que el del modelo: se guarda en el
    # checkpoint para que predict/app den un veredicto de TruFor por separado.
    thr_trufor, bal_trufor = best_threshold(val_y, np.asarray(val_ds.scores), "bal_acc")
    print(f"baseline TruFor (val): AUC {base['auc']:.3f} | AP {base['ap']:.3f} | "
          f"F1@0.5 {base['f1']:.3f} | bal* {bal_trufor:.3f}@{thr_trufor:.2f}")

    # ---- modelo -----------------------------------------------------------
    if a.backbone == "scratch":
        cfg = dict(arch="scratch", in_chans=in_chans, img_size=a.size, patch=a.patch,
                   dim=a.dim, depth=a.depth, heads=a.heads, drop=a.drop,
                   attn_drop=a.attn_drop, drop_path=a.drop_path,
                   use_score=not a.no_score, residual=not a.no_residual)
    else:
        cfg = dict(arch="backbone", backbone=a.backbone, in_chans=in_chans,
                   img_size=a.size, pretrained=a.pretrained and not resume,
                   drop=a.drop, drop_path=a.drop_path, use_score=not a.no_score,
                   residual=not a.no_residual, ft=a.ft,
                   unfreeze_blocks=a.unfreeze_blocks)
    model = build_model(**cfg).to(device)
    if hasattr(model, "describe"):
        print(f"modelo: {model.describe()}")
    else:
        print(f"modelo: ViT desde cero | {n_params(model):.1f}M parámetros "
              f"({a.depth} bloques, dim {a.dim}, patch {a.patch})")

    lr_backbone = a.lr_backbone if a.lr_backbone > 0 else a.lr / 10
    groups = param_groups(model, a.wd, a.lr, lr_backbone, a.layer_decay)
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999))
    rates = sorted({g["lr"] for g in groups})
    roles = dict(Counter(g["name"] for g in groups))
    extra = ("" if a.backbone == "scratch"
             else f" | backbone {lr_backbone:.1e}, layer-decay {a.layer_decay}")
    print(f"lr: {len(groups)} grupos {roles}, de {rates[0]:.1e} a {rates[-1]:.1e}{extra}")

    def lr_lambda(ep):
        if ep < a.warmup:
            return (ep + 1) / max(1, a.warmup)
        prog = (ep - a.warmup) / max(1, a.epochs - a.warmup)
        return a.min_lr + (1 - a.min_lr) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    if a.pos_weight == "auto":
        pw = pos_weight(train_rows)
    elif a.pos_weight == "none":
        pw = 1.0
    else:
        pw = float(a.pos_weight)
    pw_t = torch.tensor(pw, device=device)
    aux = a.aux_weight if model.residual else 0.0
    print(f"pos_weight={pw:.2f} | aux_weight={aux:.2f}")
    if a.no_score and a.no_residual:
        print("score de TruFor: NO entra al modelo (la probabilidad es sólo del clasificador; "
              "TruFor sigue entrando como mapas)")

    ema = EMA(model, a.ema) if a.ema > 0 else None
    eval_model = copy.deepcopy(model).to(device) if ema else model

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, **vars(a), "pos_weight_used": pw}, indent=2))
    log_path = out / "log.csv"
    if not log_path.exists() or a.fresh:
        log_path.write_text("epoch,lr,train_loss,val_loss,acc,bal_acc,f1,auc,ap,thr,f1_best,secs\n")

    start, best, bad = 0, -1.0, 0
    if resume:
        ck = torch.load(last, map_location=device, weights_only=False)
        old = ck.get("args", {})
        # `old.get(k, "<no registrado>")`: un checkpoint viejo no guardó los flags
        # nuevos, y reanudarlo con otro `aux_weight`/`ft` cambia el entrenamiento
        # a mitad de camino sin que se note. Mejor avisar de más.
        watched = ("backbone", "ft", "pretrained", "aux_weight", "no_score",
                   "no_residual", "channels", "size")
        changed = [k for k in watched
                   if old.get(k, "<no registrado>") != vars(a).get(k)]
        if changed:
            print(f"AVISO: reanudás con flags distintos a la corrida guardada: {changed}. "
                  "Si querés comparar de cero, usá --fresh o un --out nuevo.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck.get("bad", 0)
        print(f"Reanudando desde la época {start + 1} (mejor AUC {best:.4f})")

    # ---- loop -------------------------------------------------------------
    t0 = time.monotonic()
    for ep in range(start, a.epochs):
        model.train()
        total, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y, score) in enumerate(train_dl):
            x, y, score = x.to(device), y.to(device), score.to(device)
            y_s = y * (1 - a.label_smoothing) + a.label_smoothing / 2
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logit, vit_logit = model(x, score, return_parts=True)
                loss = F.binary_cross_entropy_with_logits(logit, y_s, pos_weight=pw_t)
                if a.aux_weight > 0 and model.residual:
                    # Supervisar también la rama sin el prior: si no, el camino más
                    # barato es dejarla en cero y limitarse a atenuar el score de
                    # TruFor (lo que pasó en el primer run).
                    loss = loss + a.aux_weight * F.binary_cross_entropy_with_logits(
                        vit_logit, y_s, pos_weight=pw_t)
                loss = loss / a.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % a.grad_accum == 0 or i + 1 == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)
            total += loss.item() * a.grad_accum
            n += 1
            if a.limit_steps and i + 1 >= a.limit_steps:
                break
        sched.step()

        if ema:
            eval_model.load_state_dict(ema.state_dict())
        # La validación se mide siempre completa: --limit-steps sólo acelera el
        # entrenamiento del smoke test.
        y_true, p = predict(eval_model, val_dl, device)
        if len(np.unique(y_true)) < 2:
            print("AVISO: la validación quedó con una sola clase: AUC y AP no se pueden "
                  "calcular. Revisá el split o el manifest.")
        m = metrics(y_true, p)
        # Dos umbrales: el de operación (balanced accuracy) y el que maximiza F1,
        # que se guarda sólo para comparar con corridas viejas.
        thr, balb = best_threshold(y_true, p, "bal_acc")
        thr_f1, f1b = best_threshold(y_true, p, "f1")
        val_loss = float(F.binary_cross_entropy(
            torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(y_true, dtype=torch.float32)).item())
        secs = time.monotonic() - t0
        t0 = time.monotonic()

        print(f"ep {ep + 1:03d}/{a.epochs} | lr {sched.get_last_lr()[0]:.1e} | "
              f"loss {total / max(n, 1):.3f} | val {val_loss:.3f} | "
              f"acc {m['acc']:.3f} bal {m['bal_acc']:.3f} F1 {m['f1']:.3f} "
              f"AUC {m['auc']:.3f} AP {m['ap']:.3f} | "
              f"bal* {balb:.3f}@{thr:.2f} F1* {f1b:.3f}@{thr_f1:.2f} | {secs:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep + 1, f"{sched.get_last_lr()[0]:.6g}", f"{total / max(n, 1):.4f}",
                                    f"{val_loss:.4f}", f"{m['acc']:.4f}", f"{m['bal_acc']:.4f}",
                                    f"{m['f1']:.4f}", f"{m['auc']:.4f}", f"{m['ap']:.4f}",
                                    f"{thr:.2f}", f"{f1b:.4f}", f"{secs:.0f}"])

        improved = m["auc"] > best
        if improved:
            best = m["auc"]
            bad = 0
            save_atomic({"model": eval_model.state_dict(), "cfg": cfg, "epoch": ep,
                         "metrics": m, "thr": thr, "thr_f1": thr_f1,
                         "bal_best": balb, "f1_best": f1b,
                         "thr_trufor": thr_trufor, "bal_trufor": bal_trufor,
                         "trufor_metrics": base}, out / "best.pt")
        else:
            bad += 1
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "ema": ema.state_dict() if ema else None,
                     "epoch": ep, "best": best, "bad": bad, "cfg": cfg, "args": vars(a)},
                    out / "last.pt")

        if a.patience and bad >= a.patience:
            print(f"Early stopping: {a.patience} épocas sin mejorar AUC.")
            break

    print(f"\nListo. Mejor AUC de validación: {best:.4f} | checkpoints en {out}/")


if __name__ == "__main__":
    main()
