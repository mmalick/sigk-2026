import torch
from torch import nn
import torch.nn.functional as F
import lpips


class GeneratorLoss(nn.Module):
    def __init__(self, device, lambda_l1: float = 25.0, lambda_lpips: float = 5.0, fg_weight: float = 1.0):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_lpips = lambda_lpips
        self.fg_weight = fg_weight
        self.lpips_net = lpips.LPIPS(net="alex").to(device).eval()
        for p in self.lpips_net.parameters():
            p.requires_grad_(False)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, fake, real):
        adv = self.bce(logits, torch.ones_like(logits))
        if self.fg_weight > 1.0:
            fg_mask = (real.max(dim=1, keepdim=True).values > -0.95).float()
            weights = 1.0 + (self.fg_weight - 1.0) * fg_mask
            l1 = (weights * (fake - real).abs()).mean()
        else:
            l1 = F.l1_loss(fake, real)
        perceptual = self.lpips_net(fake, real).mean()
        total = adv + self.lambda_l1 * l1 + self.lambda_lpips * perceptual
        return total, {
            "adv": adv.detach(),
            "L1": l1.detach(),
            "LPIPS": perceptual.detach(),
        }
