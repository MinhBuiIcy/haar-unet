import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBN(nn.Sequential):
    def __init__(self, in_dim, out_dim, kernel_size=1, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(in_dim, out_dim, kernel_size, stride, kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_dim),
        )


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class GDFN(nn.Module):
    def __init__(self, dim, expansion):
        super().__init__()
        hidden = int(dim * expansion)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        a, b = self.dwconv(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(a) * b)


class LocalMixer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv3 = ConvBN(dim, dim, 3, groups=dim)
        self.conv1 = ConvBN(dim, dim, 1, groups=dim)
        self.identity = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.conv3(x) + self.conv1(x) + self.identity(x)

    @torch.no_grad()
    def fuse(self):
        point = self.conv1[0].weight
        branches = [
            (self.conv3[0].weight, self.conv3[1]),
            (F.pad(point, [1] * 4), self.conv1[1]),
            (F.pad(torch.ones_like(point), [1] * 4), self.identity),
        ]
        weight, bias = 0, 0
        for kernel, bn in branches:
            scale = bn.weight / (bn.running_var + bn.eps).sqrt()
            weight = weight + kernel * scale.view(-1, 1, 1, 1)
            bias = bias + bn.bias - bn.running_mean * scale
        dim = len(bias)
        conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim).to(weight)
        conv.weight.copy_(weight)
        conv.bias.copy_(bias)
        return conv


class StripGatedMixer(nn.Module):
    def __init__(self, dim, kernel_size=11):
        super().__init__()
        pad = kernel_size // 2
        self.proj_in = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.local = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.horizontal = nn.Conv2d(dim, dim, (1, kernel_size), padding=(0, pad), groups=dim, bias=False)
        self.vertical = nn.Conv2d(dim, dim, (kernel_size, 1), padding=(pad, 0), groups=dim, bias=False)
        self.gate = nn.Conv2d(dim, dim, 1)
        self.proj_out = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        context, gate = self.proj_in(x).chunk(2, dim=1)
        context = self.local(context) + self.horizontal(context) + self.vertical(context)
        return self.proj_out(context * torch.sigmoid(self.gate(gate)))


class RestorationBlock(nn.Module):
    def __init__(self, dim, mixer, expansion):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.mixer = mixer(dim)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, expansion)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class HaarDownsample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        haar = torch.tensor([
            [[1, 1], [1, 1]],
            [[1, -1], [1, -1]],
            [[1, 1], [-1, -1]],
            [[1, -1], [-1, 1]],
        ]) / 2
        self.register_buffer("haar", haar.unsqueeze(1).repeat(in_dim, 1, 1, 1), persistent=False)
        self.proj = ConvBN(in_dim * 4, out_dim)

    def forward(self, x):
        return self.proj(F.conv2d(x, self.haar, stride=2, groups=x.shape[1]))


class FeatureRecurrentRefinement(nn.Module):
    def __init__(self, dim, steps):
        super().__init__()
        self.steps = steps
        self.rain_proj = nn.Conv2d(3, dim, 1)
        self.norm = LayerNorm2d(dim)
        self.gate = nn.Conv2d(dim * 3, dim * 2, 1)
        self.candidate = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, rainy):
        rain = self.rain_proj(F.interpolate(rainy, size=x.shape[-2:], mode="bilinear", align_corners=False))
        base = hidden = self.norm(x)
        for _ in range(self.steps):
            update, reset = torch.sigmoid(self.gate(torch.cat([base, hidden, rain], 1))).chunk(2, dim=1)
            candidate = self.candidate(torch.cat([base, reset * hidden, rain], 1))
            hidden = hidden + self.alpha * update * (candidate - hidden)
        return x + self.alpha * (hidden - base)


def upsample_head(dim, out_dim):
    return nn.Sequential(
        nn.ConvTranspose2d(dim, dim // 2, 2, 2),
        nn.GELU(),
        nn.ConvTranspose2d(dim // 2, dim // 2, 2, 2),
        nn.GELU(),
        nn.Conv2d(dim // 2, out_dim, 3, padding=1),
    )


class HaarUNet(nn.Module):
    def __init__(self, channels=(55, 110, 220, 440), depth=2, expansion=3, steps=2):
        super().__init__()
        c0, c1 = channels[:2]

        def stage(level):
            mixer = LocalMixer if level == 0 else StripGatedMixer
            return nn.Sequential(*[RestorationBlock(channels[level], mixer, expansion) for _ in range(depth)])

        self.stem = nn.Sequential(ConvBN(3, c0 // 2, 3, 2), nn.GELU(), ConvBN(c0 // 2, c0, 3, 2))
        self.encoder = nn.ModuleList([stage(i) for i in range(4)])
        self.downs = nn.ModuleList([HaarDownsample(channels[i], channels[i + 1]) for i in range(3)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(channels[i + 1], channels[i], 2, 2) for i in (2, 1, 0)])
        self.fuses = nn.ModuleList([ConvBN(channels[i] * 2, channels[i]) for i in (2, 1, 0)])
        self.decoder = nn.ModuleList([stage(i) for i in (2, 1, 0)])
        self.frr = FeatureRecurrentRefinement(c0, steps) if steps else None
        self.head = upsample_head(c0, 3)
        self.sigma_head = upsample_head(c0, 1)
        self.sigma_aux = nn.ModuleList([nn.Conv2d(c0, 1, 1), nn.Conv2d(c1, 1, 1)])

    def forward(self, rainy):
        x = self.stem(rainy)
        skips = []
        for stage, down in zip(self.encoder, self.downs):
            x = stage(x)
            skips.append(x)
            x = down(x)
        x = self.encoder[-1](x)

        features = []
        for up, fuse, stage in zip(self.ups, self.fuses, self.decoder):
            x = stage(fuse(torch.cat([up(x), skips.pop()], 1)))
            features.append(x)
        if self.frr is not None:
            x = self.frr(x, rainy)

        sigmas = [self.sigma_head(x), self.sigma_aux[0](x), self.sigma_aux[1](features[1])]
        return rainy + self.head(x), [F.softplus(s) for s in sigmas]

    def fuse(self):
        for module in list(self.modules()):
            if isinstance(module, RestorationBlock) and isinstance(module.mixer, LocalMixer):
                module.mixer = module.mixer.fuse()
        return self
