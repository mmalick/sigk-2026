from pathlib import Path
import argparse
import json
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.networks import Discriminator, build_generator
from training.losses import GeneratorLoss
from utils.config import COND_MODE, NOISE_DIM, get_cond_dim
from utils.data import RenderDataset


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_preview_grid(generator, val_loader, device, out_path: Path, max_items: int = 8):
    generator.eval()
    real_batch, cond_batch, _ = next(iter(val_loader))
    real_batch = real_batch[:max_items].to(device)
    cond_batch = cond_batch[:max_items].to(device)
    with torch.no_grad():
        noise = (
            torch.zeros(cond_batch.size(0), generator.noise_dim, device=device)
            if generator.noise_dim > 0
            else None
        )
        fake_batch = generator(cond_batch, noise)

    def to_u8(tensor):
        return (((tensor.clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)

    tiles = []
    for i in range(real_batch.size(0)):
        pair = np.concatenate([to_u8(real_batch[i]), to_u8(fake_batch[i])], axis=0)
        tiles.append(pair)
    grid = np.concatenate(tiles, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "dataset"))
    p.add_argument("--output", default=str(ROOT / "checkpoints"))
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=None, help="Opcjonalny osobny lr dla D (domyślnie jak --lr)")
    p.add_argument("--arch", choices=["simple", "coord"], default="simple")
    p.add_argument("--cond-mode", choices=["relative", "raw"], default=COND_MODE)
    p.add_argument("--noise-dim", type=int, default=NOISE_DIM)
    p.add_argument("--lambda-l1", type=float, default=25.0)
    p.add_argument("--lambda-lpips", type=float, default=5.0)
    p.add_argument("--fg-weight", type=float, default=1.0, help="Waga L1 dla pikseli kulki względem czarnego tła")
    p.add_argument("--real-smooth", type=float, default=1.0, help="Label smoothing dla prawdziwych etykiet D (np. 0.9)")
    p.add_argument("--cache-ram", action="store_true", help="Preload dataset tensors in RAM (recommended on Colab)")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    seed_all(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    print(f"Arch: {a.arch}, cond_mode: {a.cond_mode} (cond_dim={get_cond_dim(a.cond_mode)}), noise_dim={a.noise_dim}")

    data = Path(a.data)
    split_path = data / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Brak {split_path}. Uruchom najpierw: python scripts/prepare_split.py")
    sp = json.loads(split_path.read_text(encoding="utf-8"))

    tr_ds = RenderDataset(data, indices=sp["train"], cond_mode=a.cond_mode, cache_in_ram=a.cache_ram)
    va_ds = RenderDataset(data, indices=sp["test"], cond_mode=a.cond_mode, cache_in_ram=a.cache_ram)

    workers = 0 if a.cache_ram else 2
    pin = dev.type == "cuda"
    tr = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    va = DataLoader(va_ds, batch_size=a.batch_size, shuffle=False, num_workers=workers, pin_memory=pin)

    cond_dim = get_cond_dim(a.cond_mode)
    G = build_generator(a.arch, cond_dim=cond_dim, noise_dim=a.noise_dim).to(dev)
    D = Discriminator(cond_dim=cond_dim).to(dev)

    lr_d = a.lr if a.lr_d is None else a.lr_d
    og = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    gl = GeneratorLoss(dev, lambda_l1=a.lambda_l1, lambda_lpips=a.lambda_lpips, fg_weight=a.fg_weight)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    hist = []
    start = 0
    best = float("inf")
    latest = out / "latest.pt"

    if a.resume and latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        og.load_state_dict(ck["og"])
        od.load_state_dict(ck["od"])
        start = ck["epoch"]
        best = ck["best"]
        hist = ck.get("history", [])
        print(f"Wznowiono od epoki {start}, best={best:.4f}")

    for ep in range(start, a.epochs):
        G.train()
        D.train()
        sums = {"G": 0.0, "D": 0.0, "adv": 0.0, "L1": 0.0, "LPIPS": 0.0}
        for real, c, _ in tqdm(tr, desc=f"Epoch {ep + 1}/{a.epochs}"):
            real, c = real.to(dev), c.to(dev)

            with torch.no_grad():
                fake0 = G(c)
            od.zero_grad(set_to_none=True)
            real_logits = D(real, c)
            fake_logits = D(fake0, c)
            ld = 0.5 * (
                bce(real_logits, torch.full_like(real_logits, a.real_smooth))
                + bce(fake_logits, torch.zeros_like(fake_logits))
            )
            ld.backward()
            od.step()

            og.zero_grad(set_to_none=True)
            fake = G(c)
            lg, parts = gl(D(fake, c), fake, real)
            lg.backward()
            og.step()

            sums["G"] += lg.item()
            sums["D"] += ld.item()
            for k in ("adv", "L1", "LPIPS"):
                sums[k] += parts[k].item()

        row = {k: v / max(1, len(tr)) for k, v in sums.items()}
        row["epoch"] = ep + 1

        G.eval()
        vloss = 0.0
        with torch.no_grad():
            for real, c, _ in va:
                real, c = real.to(dev), c.to(dev)
                noise = torch.zeros(real.size(0), G.noise_dim, device=dev) if G.noise_dim > 0 else None
                pred = G(c, noise)
                vloss += (nn.functional.l1_loss(pred, real) + gl.lpips_net(pred, real).mean()).item()
        vloss /= max(1, len(va))
        row["val_reconstruction"] = vloss
        hist.append(row)

        new_best = min(best, vloss)
        state = {
            "epoch": ep + 1,
            "arch": a.arch,
            "cond_mode": a.cond_mode,
            "cond_dim": cond_dim,
            "noise_dim": a.noise_dim,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "og": og.state_dict(),
            "od": od.state_dict(),
            "best": new_best,
            "history": hist,
        }
        torch.save(state, latest)
        pd.DataFrame(hist).to_csv(out / "training_history.csv", index=False)
        if vloss < best:
            best = vloss
            torch.save(state, out / "best.pt")

        if (ep + 1) % 10 == 0 or ep == 0 or (ep + 1) == a.epochs:
            _save_preview_grid(G, va, dev, out / "samples" / f"epoch_{ep + 1:03d}.png")

        print({**row, "best": best})

    print("Gotowe. Checkpointy:", out)


if __name__ == "__main__":
    main()
