import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


def find_pairs(root):
    root = Path(root)
    pairs = [(p, root / "gt" / p.name.replace("_rain", "_clean")) for p in sorted((root / "data").glob("*_rain.*"))]
    if not pairs:
        raise FileNotFoundError(f"no image pairs in {root}")
    return pairs


def random_box(height, width, scale):
    h = max(1, int(scale * height * random.uniform(0.5, 1.5)))
    w = max(1, int(scale * width * random.uniform(0.5, 1.5)))
    y, x = random.randint(0, height - h), random.randint(0, width - w)
    return ..., slice(y, y + h), slice(x, x + w)


def swap_high_frequencies(base, donor, ratio):
    fy = torch.fft.fftfreq(base.shape[-2]).view(-1, 1)
    fx = torch.fft.fftfreq(base.shape[-1]).view(1, -1)
    high = torch.sqrt(fy ** 2 + fx ** 2) >= ratio * 0.5
    return torch.fft.ifft2(torch.where(high, torch.fft.fft2(donor), torch.fft.fft2(base))).real.clamp(0, 1)


class PairDataset(Dataset):
    def __init__(self, root, size=None, aug=None):
        self.pairs = find_pairs(root)
        self.size = size
        self.aug = aug

    def __len__(self):
        return len(self.pairs)

    def load(self, index):
        rainy, clean = self.pairs[index]
        return torch.stack([to_tensor(Image.open(path).convert("RGB")) for path in (rainy, clean)])

    def sample(self, index):
        pair = self.load(index)
        height, width = pair.shape[-2:]
        y, x = random.randint(0, height - self.size), random.randint(0, width - self.size)
        pair = pair[..., y:y + self.size, x:x + self.size]
        if random.random() < 0.5:
            pair = pair.flip(-1)
        if random.random() < 0.5:
            pair = pair.flip(-2)
        pair = torch.rot90(pair, random.randint(0, 3), (-2, -1)).clone()
        if random.random() < self.aug["cutblur"]:
            box = random_box(self.size, self.size, 0.5)
            pair[0][box] = pair[1][box]
        if random.random() < self.aug["gamma"]:
            pair = pair ** random.uniform(0.8, 1.2)
        if random.random() < self.aug["rgb_shuffle"]:
            pair = pair[:, torch.tensor(random.sample(range(3), 3))]
        return pair

    def sample_other(self, index):
        return self.sample((index + random.randrange(1, len(self.pairs))) % len(self.pairs))

    def __getitem__(self, index):
        if self.size is None:
            return tuple(self.load(index))
        pair = self.sample(index)
        if random.random() < self.aug["cutmix"]:
            box = random_box(self.size, self.size, 0.5)
            pair[box] = self.sample_other(index)[box]
        if random.random() < self.aug["freq_cutmix"]:
            pair = swap_high_frequencies(pair, self.sample_other(index), 0.3)
        return tuple(pair)
