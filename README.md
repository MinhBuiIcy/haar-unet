# Haar U-Net

PyTorch code for *A Compute-efficient Haar U-Net with Strip-Gated Mixer for Single-Image Raindrop Removal*.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or later. Training uses bfloat16 autocast and needs a CUDA GPU that supports it.

## Data

Download the [Qian raindrop dataset](https://github.com/rui1996/DeRaindrop) and arrange it as follows:

```
data/qian/
├── train/{data,gt}/
├── test_a/{data,gt}/
└── test_b/{data,gt}/
```

## Training

```bash
python train.py --stage 1
python train.py --stage 2 --init runs/ckpt_stage1.pt
```

Settings are in `config.yaml`.

## Evaluation

```bash
python test.py --weights runs/ckpt_stage2.pt --data data/qian/test_a
```

Add `--save <dir>` to write the restored images.
