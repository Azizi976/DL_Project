"""Dataset: a resized photo -> normalised tensor, and its target (x, y) in normalised metres."""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_transform(train, color_jitter=True):
    steps = []
    if train and color_jitter:
        # Why: phones and hours differ. No horizontal flip: a mirrored place does not exist.
        steps.append(transforms.ColorJitter(brightness=0.3, contrast=0.3))
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class GPSDataset(Dataset):
    def __init__(self, image_dir, names, targets, transform):
        self.image_dir = Path(image_dir)
        self.names = list(names)
        self.targets = torch.tensor(targets, dtype=torch.float32)  # (N, 2) normalised metres
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = Image.open(self.image_dir / self.names[i]).convert("RGB")
        return self.transform(img), self.targets[i]
