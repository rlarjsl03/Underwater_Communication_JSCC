"""SUIM image-only loader and synthetic smoke-test images."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import Dataset, Subset
from PIL import Image

EXTS={'.png','.jpg','.jpeg','.bmp'}

class ImageFiles(Dataset):
    def __init__(self, directory, image_size=128):
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(
                f'SUIM image directory does not exist: {directory}. '
                'See README.md for dataset placement instructions.'
            )
        self.paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in EXTS)
        if not self.paths:
            raise FileNotFoundError(f'no images found at {directory}')
        self.image_size=image_size
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            arr=np.asarray(img.convert('RGB').resize((self.image_size,self.image_size),Image.Resampling.BILINEAR), dtype=np.float32)/255.0
        return torch.from_numpy(arr).permute(2,0,1).contiguous()

class SyntheticImages(Dataset):
    """ONLY pipeline smoke tests. Do not report synthetic numbers as research results."""
    def __init__(self, count=16, image_size=128, seed=12):
        if count < 2:
            raise ValueError('synthetic smoke data requires at least two images')
        g=torch.Generator().manual_seed(seed)
        low_resolution = torch.rand(count, 3, 8, 8, generator=g)
        smooth = functional.interpolate(
            low_resolution,
            size=(image_size, image_size),
            mode='bilinear',
            align_corners=False,
        )
        horizontal = torch.linspace(0, 1, image_size).view(1, 1, 1, image_size)
        vertical = torch.linspace(0, 1, image_size).view(1, 1, image_size, 1)
        gradients = torch.cat(
            (
                horizontal.expand(count, 1, image_size, image_size),
                vertical.expand(count, 1, image_size, image_size),
                (horizontal * vertical).expand(count, 1, image_size, image_size),
            ),
            dim=1,
        )
        self.images=(0.7*smooth+0.3*gradients).clamp(0,1)
    def __len__(self):
        return self.images.shape[0]
    def __getitem__(self, idx):
        return self.images[idx]

def split_train_val(dataset, val_fraction=0.1, seed=42):
    indices=list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    nval=max(1, int(len(dataset)*val_fraction))
    return Subset(dataset, indices[nval:]), Subset(dataset, indices[:nval])
