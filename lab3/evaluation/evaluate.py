from pathlib import Path
import argparse
import json
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import directed_hausdorff
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import Metrics, flip_metric
from models.networks import build_generator
from utils.config import IMAGE_SIZE, encode_condition, get_cond_dim


def hausdorff_canny(ref_u8: np.ndarray, gen_u8: np.ndarray) -> tuple[float, str]:
    ea = cv2.Canny(cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY), 100, 200)
    eb = cv2.Canny(cv2.cvtColor(gen_u8, cv2.COLOR_RGB2GRAY), 100, 200)
    pa = np.argwhere(ea > 0)
    pb = np.argwhere(eb > 0)

    if len(pa) == 0 and len(pb) == 0:
        return 0.0, "both_empty"
    if len(pa) == 0:
        return float("nan"), "ref_empty"
    if len(pb) == 0:
        return float(np.hypot(ref_u8.shape[0], ref_u8.shape[1])), "gen_empty"
    dist = float(max(directed_hausdorff(pa, pb)[0], directed_hausdorff(pb, pa)[0]))
    return dist, "ok"


def _save_training_curves(history_csv: Path, out_path: Path):
    if not history_csv.exists():
        return
    hist = pd.read_csv(history_csv)
    if hist.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(hist["epoch"], hist["G"], label="G total")
    axes[0].plot(hist["epoch"], hist["D"], label="D")
    axes[0].set_title("GAN Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "val_reconstruction" in hist.columns:
        axes[1].plot(hist["epoch"], hist["val_reconstruction"], label="Val (L1 + LPIPS)")
    axes[1].plot(hist["epoch"], hist["L1"], label="Train L1")
    axes[1].plot(hist["epoch"], hist["LPIPS"], label="Train LPIPS")
    axes[1].set_title("Reconstruction & Perceptual")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "dataset"))
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "best.pt"))
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    p.add_argument("--method-name", default="neural_renderer")
    p.add_argument("--limit", type=int, default=600)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.data)
    df = pd.read_csv(data / "conditions.csv")
    split = json.loads((data / "split.json").read_text(encoding="utf-8"))

    ck_path = Path(a.checkpoint)
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    arch = ck.get("arch", "simple")
    cond_mode = ck.get("cond_mode", "relative")
    cond_dim = ck.get("cond_dim", get_cond_dim(cond_mode))
    noise_dim = ck.get("noise_dim", 0)

    G = build_generator(arch, cond_dim=cond_dim, noise_dim=noise_dim).to(dev)
    G.load_state_dict(ck["G"])
    G.eval()

    ms = Metrics(dev)
    rows = []
    out_dir = Path(a.out_dir)
    ex = out_dir / "examples"
    ex.mkdir(parents=True, exist_ok=True)
    panel_tiles = []

    for j, idx in enumerate(split["test"][: a.limit]):
        row = df.iloc[idx]
        vals = [
            row.obj_x, row.obj_y, row.obj_z,
            row.diffuse_r, row.diffuse_g, row.diffuse_b,
            row.shininess,
            row.light_x, row.light_y, row.light_z,
        ]
        c = torch.tensor(encode_condition(vals, mode=cond_mode), dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            noise = torch.zeros(1, G.noise_dim, device=dev) if G.noise_dim > 0 else None
            pred = G(c, noise)[0].cpu()
        gen = (((pred.clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        ref = np.asarray(Image.open(data / "images" / row.image).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))

        m = ms.basic(ref, gen)
        h, h_status = hausdorff_canny(ref, gen)
        flip_val, flip_err_map = flip_metric(ref, gen, return_map=True)

        rows.append({
            "index": int(idx),
            "image": row.image,
            "FLIP": flip_val,
            "LPIPS": m["LPIPS"],
            "SSIM": m["SSIM"],
            "Hausdorff": h,
            "Hausdorff_status": h_status,
        })

        if j < 12:
            Image.fromarray(ref).save(ex / f"reference_{j:02}.png")
            Image.fromarray(gen).save(ex / f"generated_{j:02}.png")
            flip_u8 = (np.clip(flip_err_map, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(flip_u8).save(ex / f"flip_{j:02}.png")
            if j < 8:
                panel_tiles.append(np.concatenate([ref, gen, flip_u8], axis=0))

    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "metrics.csv", index=False)

    summary = result[["FLIP", "LPIPS", "SSIM", "Hausdorff"]].agg(["mean", "std", "min", "max"])
    summary.to_csv(out_dir / "summary.csv")

    if panel_tiles:
        Image.fromarray(np.concatenate(panel_tiles, axis=1)).save(out_dir / "comparison_grid.png")

    _save_training_curves(ck_path.parent / "training_history.csv", out_dir / "training_curves.png")

    mean_row = summary.loc["mean"]
    table_md = (
        "| Metoda | FLIP | LPIPS | SSIM | Hausdorff |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"| {a.method_name} | {mean_row['FLIP']:.4f} | {mean_row['LPIPS']:.4f} | "
        f"{mean_row['SSIM']:.4f} | {mean_row['Hausdorff']:.4f} |\n"
    )
    (out_dir / "report_table.md").write_text(table_md, encoding="utf-8")

    print("\n=== Podsumowanie (test:", len(result), "obrazów) ===")
    print(summary)
    print("\nStatusy Canny/Hausdorff:\n", result["Hausdorff_status"].value_counts())
    print(f"\nTabela wynikowa (zapisana do {out_dir / 'report_table.md'}):\n" + table_md)


if __name__ == "__main__":
    main()
