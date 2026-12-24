from copy import deepcopy

import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure


def rgb_to_y(x):
    weight = x.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return ((x * weight).sum(1, keepdim=True) + 16) / 255


def psnr_ssim(pred, target):
    pred, target = rgb_to_y(pred), rgb_to_y(target)
    mse = (pred.double() - target.double()).square().mean()
    return -10 * mse.log10().item(), structural_similarity_index_measure(pred, target, data_range=1.0).item()


@torch.inference_mode()
def restore(model, image, patch=128, stride=96):
    height, width = image.shape[-2:]
    pad_h, pad_w = (max(patch - n, 0) or -(n - patch) % stride for n in (height, width))
    image = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
    window = torch.hann_window(patch, periodic=False, device=image.device).clamp_min(1e-3)
    window = window[:, None] * window[None]
    output, weight = torch.zeros_like(image), torch.zeros_like(image)
    for y in range(0, image.shape[-2] - patch + 1, stride):
        for x in range(0, image.shape[-1] - patch + 1, stride):
            area = (..., slice(y, y + patch), slice(x, x + patch))
            output[area] += model(image[area])[0] * window
            weight[area] += window
    return (output / weight)[..., :height, :width].clamp(0, 1)


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for average, value in zip(self.model.state_dict().values(), model.state_dict().values()):
            if not average.is_floating_point():
                average.copy_(value)
            elif value.isfinite().all():
                average.lerp_(value, 1 - self.decay)
