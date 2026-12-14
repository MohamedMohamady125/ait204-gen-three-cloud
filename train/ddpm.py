"""Train the DDPM on MNIST, save samples and a denoising trajectory,
and persist the run to gen.runs.

Follows the annotated-diffusion reference: predict the noise added by the
forward process, simple MSE objective (Ho et al. 2020, Eq. 14).

Usage: python train/ddpm.py [--epochs 10]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import config, db
from shared.models import Diffusion, T_TRAIN, UNet

SEED = 2026
HPARAMS = {"timesteps": T_TRAIN, "beta_schedule": "linear 1e-4..0.02",
           "unet_base_channels": 32, "lr": 2e-4, "batch_size": 128,
           "epochs": 10, "optimizer": "Adam", "seed": SEED,
           "dataset": "MNIST", "objective": "epsilon-prediction MSE"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=HPARAMS["epochs"])
    args = parser.parse_args()
    HPARAMS["epochs"] = args.epochs

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # Diffusion works on [-1, 1] images.
    tfm = transforms.Compose([transforms.ToTensor(),
                              transforms.Lambda(lambda t: t * 2 - 1)])
    train_set = datasets.MNIST(config.DATA_DIR, train=True, download=True, transform=tfm)
    loader = DataLoader(train_set, batch_size=HPARAMS["batch_size"],
                        shuffle=True, num_workers=0, drop_last=True)

    model = UNet(base=HPARAMS["unet_base_channels"]).to(device)
    diffusion = Diffusion(T_TRAIN, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=HPARAMS["lr"])

    logs_dir = Path(__file__).parent / "logs"
    logs_dir.mkdir(exist_ok=True)
    log_path = logs_dir / "ddpm_train_log.jsonl"

    start = time.time()
    history = []
    for epoch in range(1, HPARAMS["epochs"] + 1):
        model.train()
        total, batches = 0.0, 0
        for x, _ in loader:
            x = x.to(device)
            t = torch.randint(0, T_TRAIN, (x.size(0),), device=device)
            noise = torch.randn_like(x)
            x_t = diffusion.q_sample(x, t, noise)
            pred = model(x_t, t)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); batches += 1
        row = {"epoch": epoch, "mse": total / batches,
               "elapsed_s": round(time.time() - start, 1)}
        history.append(row)
        print(json.dumps(row))
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
    duration = time.time() - start

    config.MODELS_DIR.mkdir(exist_ok=True)
    ckpt = config.MODELS_DIR / "ddpm.pt"
    torch.save(model.state_dict(), ckpt)

    # >=32 random samples (full 200-step schedule) + denoising trajectory
    # for a single sample at every 20th step.
    model.eval()
    gen = torch.Generator(device=device).manual_seed(SEED)
    samples, _ = diffusion.sample(model, 64, generator=gen)
    save_image(samples.cpu(), "docs/ddpm_samples.png", nrow=8)
    gen = torch.Generator(device=device).manual_seed(SEED + 1)
    _, trajectory = diffusion.sample(model, 1, generator=gen, trajectory_every=20)
    traj = torch.cat(trajectory)  # [steps, 1, 28, 28]
    save_image(traj, "docs/ddpm_denoising_trajectory.png", nrow=len(traj))

    run_row = {
        "model_family": "ddpm",
        "hyperparameters": HPARAMS,
        "training_duration_seconds": round(duration, 1),
        "train_log_path": "train/logs/ddpm_train_log.jsonl",
        "checkpoint_path": "models/ddpm.pt",
        "notes": (f"final epsilon-MSE {history[-1]['mse']:.4f}; trajectory image "
                  "docs/ddpm_denoising_trajectory.png (predicted x0 every 20th of "
                  "200 steps); FID/IS filled in by train/evaluate.py"),
    }
    try:
        row = db.insert("runs", run_row)
        print(f"persisted run {row['id']}")
    except db.SupabaseUnavailable as exc:
        print(f"WARNING: run not persisted: {exc}")
    print(f"done in {duration:.0f}s; checkpoint {ckpt}")


if __name__ == "__main__":
    main()
