import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


def charbonnier(pred, target):
    return torch.sqrt((pred - target) ** 2 + 1e-6).mean()


def sobel(pred, target):
    kernel = pred.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernel = torch.stack([kernel, kernel.t()]).unsqueeze(1).repeat(3, 1, 1, 1)
    return 2 * (F.conv2d(pred, kernel, padding=1, groups=3) - F.conv2d(target, kernel, padding=1, groups=3)).abs().mean()


def multiscale_fft(pred, target, scales=3):
    loss = 0
    for scale in range(scales):
        if scale:
            pred, target = F.avg_pool2d(pred, 2), F.avg_pool2d(target, 2)
        diff = torch.fft.rfft2(pred.float(), norm="ortho") - torch.fft.rfft2(target.float(), norm="ortho")
        loss = loss + diff.abs().mean()
    return loss


def uncertainty(sigmas, rainy, target):
    error = (rainy - target).abs().mean(1, keepdim=True)
    return sum(F.l1_loss(s, F.adaptive_avg_pool2d(error, s.shape[-2:])) for s in sigmas) / len(sigmas)


class Perceptual(nn.Module):
    def __init__(self):
        super().__init__()
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().requires_grad_(False)
        self.blocks = nn.ModuleList([features[a:b] for a, b in ((0, 4), (4, 9), (9, 16), (16, 23))])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        x, y = (pred.clamp(0, 1) - self.mean) / self.std, (target - self.mean) / self.std
        loss = 0
        for block in self.blocks:
            x, y = block(x), block(y)
            loss = loss + F.l1_loss(x, y)
        return loss / len(self.blocks)


class RestorationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.perceptual = Perceptual()

    def forward(self, pred, sigmas, rainy, target):
        return (
            charbonnier(pred, target)
            + 0.05 * multiscale_fft(pred, target)
            + 0.04 * self.perceptual(pred, target)
            + 0.05 * sobel(pred, target)
            + 0.05 * uncertainty(sigmas, rainy, target)
        )
