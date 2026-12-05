from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils.config import COND_MODE, IMAGE_SIZE, encode_condition


class RenderDataset(Dataset):
    def __init__(self, root, indices=None, cond_mode=COND_MODE, cache_in_ram=False):
        self.root = Path(root)
        self.frame = pd.read_csv(self.root / "conditions.csv")
        self.indices = list(range(len(self.frame))) if indices is None else list(indices)
        self.cond_mode = cond_mode
        self.tf = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        self._cached_images = None
        if cache_in_ram:
            self._cached_images = {}
            for idx in self.indices:
                row = self.frame.iloc[idx]
                img = Image.open(self.root / "images" / row.image).convert("RGB")
                self._cached_images[idx] = self.tf(img)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        row = self.frame.iloc[idx]
        vals = [
            row.obj_x, row.obj_y, row.obj_z,
            row.diffuse_r, row.diffuse_g, row.diffuse_b,
            row.shininess,
            row.light_x, row.light_y, row.light_z,
        ]
        if self._cached_images is not None:
            img_tensor = self._cached_images[idx]
        else:
            img = Image.open(self.root / "images" / row.image).convert("RGB")
            img_tensor = self.tf(img)

        cond = torch.tensor(encode_condition(vals, mode=self.cond_mode), dtype=torch.float32)
        return img_tensor, cond, idx
