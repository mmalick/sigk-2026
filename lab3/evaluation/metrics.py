import flip_evaluator as flip
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity


class Metrics:
    def __init__(self, device):
        self.device = device
        self.lp = lpips.LPIPS(net="alex").to(device).eval()
        for p in self.lp.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def basic(self, ref_u8: np.ndarray, gen_u8: np.ndarray) -> dict[str, float]:
        r = torch.from_numpy(ref_u8).permute(2, 0, 1).float()[None].to(self.device) / 127.5 - 1.0
        g = torch.from_numpy(gen_u8).permute(2, 0, 1).float()[None].to(self.device) / 127.5 - 1.0
        return {
            "LPIPS": float(self.lp(r, g).item()),
            "SSIM": float(structural_similarity(ref_u8, gen_u8, channel_axis=2, data_range=255)),
        }


def flip_metric(ref_u8: np.ndarray, gen_u8: np.ndarray, return_map: bool = False):
    ref_f = np.ascontiguousarray(ref_u8, dtype=np.float32) / 255.0
    gen_f = np.ascontiguousarray(gen_u8, dtype=np.float32) / 255.0
    error_map, mean_flip, _ = flip.evaluate(
        ref_f,
        gen_f,
        "LDR",
        inputsRGB=True,
        applyMagma=return_map,
        computeMeanError=True,
    )
    if return_map:
        return float(mean_flip), error_map
    return float(mean_flip)
