"""Train the VAE on MNIST, plot the ELBO, save samples and reconstructions,
and persist the run to gen.runs.

Usage: python train/vae.py [--epochs 15]
Env: SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY (run is persisted when set).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import config, db
from shared.models import VAE, vae_loss

SEED = 2026
HPARAMS = {"latent_dim": 16, "lr": 1e-3, "batch_size": 128, "epochs": 15,
           "optimizer": "Adam", "seed": SEED, "dataset": "MNIST",
           "loss": "BCE + analytic KL (negative ELBO)"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=HPARAMS["epochs"])
    args = parser.parse_args()
    HPARAMS["epochs"] = args.epochs

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    tfm = transforms.ToTensor()
    train_set = datasets.MNIST(config.DATA_DIR, train=True, download=True, transform=tfm)
    test_set = datasets.MNIST(config.DATA_DIR, train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_set, batch_size=HPARAMS["batch_size"],
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    model = VAE(HPARAMS["latent_dim"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=HPARAMS["lr"])

    logs_dir = Path(__file__).parent / "logs"
    logs_dir.mkdir(exist_ok=True)
    log_path = logs_dir / "vae_train_log.jsonl"
    history = []

    start = time.time()
    for epoch in range(1, HPARAMS["epochs"] + 1):
        model.train()
        total = total_bce = total_kld = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(x)
            loss, bce, kld = vae_loss(recon, x, mu, logvar)
            loss.backward()
            opt.step()
            total += loss.item(); total_bce += bce.item(); total_kld += kld.item()
        n = len(train_set)
        # Validation negative ELBO on held-out test split.
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                recon, mu, logvar = model(x)
                loss, _, _ = vae_loss(recon, x, mu, logvar)
                val_total += loss.item()
        row = {"epoch": epoch, "train_neg_elbo": total / n,
               "train_bce": total_bce / n, "train_kld": total_kld / n,
               "val_neg_elbo": val_total / len(test_set)}
        history.append(row)
        print(json.dumps(row))
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
    duration = time.time() - start

    config.MODELS_DIR.mkdir(exist_ok=True)
    ckpt = config.MODELS_DIR / "vae.pt"
    torch.save(model.state_dict(), ckpt)

    # ELBO curve.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs_x = [h["epoch"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs_x, [-h["train_neg_elbo"] for h in history], label="train ELBO")
    plt.plot(epochs_x, [-h["val_neg_elbo"] for h in history], label="held-out ELBO")
    plt.xlabel("epoch"); plt.ylabel("ELBO (nats / image, higher is better)")
    plt.legend(); plt.tight_layout()
    plt.savefig("docs/vae_elbo.png", dpi=120)

    # >=32 random samples and reconstructions of held-out inputs.
    model.eval()
    with torch.no_grad():
        z = torch.randn(64, HPARAMS["latent_dim"], device=device)
        samples = model.decode(z).cpu()
        save_image(samples, "docs/vae_samples.png", nrow=8)
        x, _ = next(iter(test_loader))
        x = x[:32].to(device)
        recon, _, _ = model(x)
        pairs = torch.cat([x.cpu(), recon.cpu()])
        save_image(pairs, "docs/vae_reconstructions.png", nrow=8)

    run_row = {
        "model_family": "vae",
        "hyperparameters": HPARAMS,
        "training_duration_seconds": round(duration, 1),
        "train_log_path": "train/logs/vae_train_log.jsonl",
        "checkpoint_path": "models/vae.pt",
        "notes": (f"final train negative ELBO {history[-1]['train_neg_elbo']:.2f}, "
                  f"held-out {history[-1]['val_neg_elbo']:.2f} nats/image; "
                  "FID/IS filled in by train/evaluate.py"),
    }
    try:
        row = db.insert("runs", run_row)
        print(f"persisted run {row['id']}")
    except db.SupabaseUnavailable as exc:
        print(f"WARNING: run not persisted: {exc}")
    print(f"done in {duration:.0f}s; checkpoint {ckpt}")


if __name__ == "__main__":
    main()
