import argparse
from pathlib import Path

import torch
import yaml
from torchvision.utils import save_image

from data import PairDataset
from model import HaarUNet
from utils import psnr_ssim, restore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--clean-input", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))["model"]
    if args.steps is not None:
        cfg["steps"] = args.steps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HaarUNet(**cfg).to(device).eval()
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.fuse()

    dataset = PairDataset(args.data)
    scores = []
    for (rainy, clean), (path, _) in zip(dataset, dataset.pairs):
        rainy, clean = rainy[None].to(device), clean[None].to(device)
        pred = restore(model, clean if args.clean_input else rainy)
        scores.append((*psnr_ssim(pred, clean), 255 * (pred - clean).abs().mean().item()))
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            save_image(pred, args.save / f"{path.stem}.png")
    psnr, ssim, mae = (sum(s) / len(s) for s in zip(*scores))
    print(f"{len(scores)} images  PSNR {psnr:.4f}  SSIM {ssim:.4f}  MAE {mae:.4f}")


if __name__ == "__main__":
    main()
