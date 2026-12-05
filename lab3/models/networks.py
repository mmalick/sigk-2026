import torch
from torch import nn


def _coord_grid(batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1)


class Generator(nn.Module):
    def __init__(self, cond_dim=13, noise_dim=0):
        super().__init__()
        self.cond_dim = cond_dim
        self.noise_dim = noise_dim

        self.fc = nn.Sequential(
            nn.Linear(cond_dim + noise_dim, 512),
            nn.ReLU(True),
            nn.Linear(512, 8 * 8 * 256),
            nn.ReLU(True),
        )

        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),

            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, condition, noise=None):
        if self.noise_dim > 0:
            if noise is None:
                noise = torch.randn(condition.size(0), self.noise_dim, device=condition.device)
            x = torch.cat([condition, noise], dim=1)
        else:
            x = condition
        return self.up(self.fc(x).view(-1, 256, 8, 8))


class CoordGenerator(nn.Module):
    def __init__(self, cond_dim=13, noise_dim=0):
        super().__init__()
        self.cond_dim = cond_dim
        self.noise_dim = noise_dim
        extra = 2 + cond_dim

        self.fc = nn.Sequential(
            nn.Linear(cond_dim + noise_dim, 256),
            nn.LeakyReLU(0.2, True),
            nn.Linear(256, 8 * 8 * 128),
            nn.LeakyReLU(0.2, True),
        )

        self.up1 = self._block(128 + extra, 128)
        self.up2 = self._block(128 + extra, 96)
        self.up3 = self._block(96 + extra, 64)
        self.up4 = self._block(64 + extra, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32 + extra, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, True),
        )

    def _add_coords(self, feat, condition):
        b, _, h, w = feat.shape
        coords = _coord_grid(b, h, w, feat.device)
        cmap = condition[:, :, None, None].expand(-1, -1, h, w)
        return torch.cat([feat, coords, cmap], dim=1)

    def forward(self, condition, noise=None):
        if self.noise_dim > 0:
            if noise is None:
                noise = torch.randn(condition.size(0), self.noise_dim, device=condition.device)
            x = torch.cat([condition, noise], dim=1)
        else:
            x = condition

        h = self.fc(x).view(-1, 128, 8, 8)
        h = self.up1(self._add_coords(h, condition))
        h = self.up2(self._add_coords(h, condition))
        h = self.up3(self._add_coords(h, condition))
        h = self.up4(self._add_coords(h, condition))
        return self.head(self._add_coords(h, condition))


def build_generator(arch="simple", cond_dim=13, noise_dim=0):
    if arch == "coord":
        return CoordGenerator(cond_dim=cond_dim, noise_dim=noise_dim)
    if arch == "simple":
        return Generator(cond_dim=cond_dim, noise_dim=noise_dim)
    raise ValueError(f"Nieznana architektura generatora: {arch}")


class Discriminator(nn.Module):
    def __init__(self, cond_dim=13):
        super().__init__()
        self.cond_dim = cond_dim
        self.net = nn.Sequential(
            nn.Conv2d(3 + cond_dim, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(256, 1, 8),
        )

    def forward(self, image, condition):
        c = condition[:, :, None, None].expand(-1, -1, image.shape[2], image.shape[3])
        return self.net(torch.cat([image, c], dim=1)).view(-1, 1)
