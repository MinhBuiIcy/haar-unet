import argparse
import math
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from data import PairDataset
from losses import RestorationLoss
from model import HaarUNet
from utils import EMA, psnr_ssim, restore


def lr_factor(step, total, cfg):
    if step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    floor = cfg["min_lr"] / cfg["lr"]
    progress = min((step - cfg["warmup"]) / max(1, total - cfg["warmup"]), 1)
    if cfg["schedule"] == "cosine":
        return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * progress))
    return 1 + (floor - 1) * max(0, (progress - 0.7) / 0.3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, default="runs")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--init")
    parser.add_argument("--resume")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg |= cfg[f"stage{args.stage}"]
    if args.steps is not None:
        cfg["model"]["steps"] = args.steps
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)

    train_set = PairDataset(cfg["train_dir"], cfg["crop"], cfg["aug"])
    train_loader = DataLoader(
        train_set, cfg["batch_size"], shuffle=True, num_workers=cfg["workers"],
        pin_memory=True, persistent_workers=cfg["workers"] > 0,
    )
    val_loader = DataLoader(PairDataset(cfg["val_dir"]))

    model = HaarUNet(**cfg["model"]).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    ema = EMA(model)
    criterion = RestorationLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    total = math.ceil(len(train_loader) / cfg["accumulate"]) * cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total, cfg))
    state = {"model": model, "ema": ema.model, "optimizer": optimizer, "scheduler": scheduler}
    start, best = 0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        for name, item in state.items():
            item.load_state_dict(checkpoint[name])
        start, best = checkpoint["epoch"], checkpoint["best"]

    for epoch in range(start + 1, cfg["epochs"] + 1):
        model.train()
        running = 0
        for i, (rainy, clean) in enumerate(train_loader, 1):
            rainy, clean = rainy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                loss = criterion(*model(rainy), rainy, clean)
            (loss / cfg["accumulate"]).backward()
            if i % cfg["accumulate"] == 0 or i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            ema.update(model)
            running += loss.item()
        print(f"epoch {epoch} loss {running / len(train_loader):.4f}", flush=True)

        if epoch % cfg["val_every"] and epoch != cfg["epochs"]:
            continue
        scores = [psnr_ssim(restore(ema.model, r.to(device)), c.to(device)) for r, c in val_loader]
        psnr, ssim = (sum(s) / len(s) for s in zip(*scores))
        print(f"epoch {epoch} psnr {psnr:.4f} ssim {ssim:.4f}", flush=True)
        if psnr > best:
            best = psnr
            torch.save(ema.model.state_dict(), args.output / f"ckpt_stage{args.stage}.pt")
        torch.save(
            {name: item.state_dict() for name, item in state.items()} | {"epoch": epoch, "best": best},
            args.output / f"resume_stage{args.stage}.pt",
        )


if __name__ == "__main__":
    main()
