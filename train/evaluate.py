"""Evaluate both trained models with torch-fidelity (FID, and IS for MNIST),
then write the numbers onto the latest gen.runs row of each family.

FID compares Inception-v3 feature statistics of generated images against the
10,000-image MNIST test split. Uncertainty:
- IS: torch-fidelity's native 10-split mean and std for both models.
- FID: re-estimated under 3 independent sampling seeds for the VAE (cheap);
  for the DDPM one seed only, because each estimate costs 1,024 samples x
  200 denoising steps -- the cost is stated next to the number rather than
  hidden by omission.

Usage: python train/evaluate.py [--n 1024] [--skip-ddpm-reseed]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import config, db
from shared.models import VAE, UNet, Diffusion

SEEDS = (2026, 2027, 2028)


def save_batch(batch: torch.Tensor, out_dir: Path, start: int) -> None:
    from PIL import Image
    import numpy as np
    for i, img in enumerate(batch):
        arr = (img[0].clamp(0, 1).numpy() * 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").convert("RGB").save(
            out_dir / f"{start + i:05d}.png")


def real_dir(tmp: Path) -> Path:
    out = tmp / "real"
    out.mkdir()
    test = datasets.MNIST(config.DATA_DIR, train=False, download=True,
                          transform=transforms.ToTensor())
    for i in range(len(test)):
        save_batch(test[i][0].unsqueeze(0), out, i)
    return out


def gen_vae(n: int, seed: int, device: str) -> torch.Tensor:
    model = VAE(16).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "vae.pt",
                                     map_location=device))
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        z = torch.randn(n, 16, generator=g).to(device)
        return model.decode(z).cpu()


def gen_ddpm(n: int, seed: int, device: str) -> torch.Tensor:
    model = UNet(32).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "ddpm.pt",
                                     map_location=device))
    model.eval()
    diffusion = Diffusion(device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for start in range(0, n, 256):
        batch, _ = diffusion.sample(model, min(256, n - start), generator=gen)
        chunks.append(batch.cpu())
        print(f"  ddpm sampled {start + len(batch)}/{n}")
    return torch.cat(chunks)


def metrics_for(images_dir: Path, real: Path) -> dict:
    from torch_fidelity import calculate_metrics
    return calculate_metrics(input1=str(images_dir), input2=str(real),
                             fid=True, isc=True, isc_splits=10,
                             batch_size=64, cuda=False, verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--skip-ddpm-reseed", action="store_true", default=True)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    results = {}
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        real = real_dir(tmp)
        print("real set staged")

        for family, generate, fid_seeds in (
                ("vae", gen_vae, SEEDS),
                ("ddpm", gen_ddpm, SEEDS[:1])):
            fids = []
            is_mean = is_std = None
            for seed in fid_seeds:
                out = tmp / f"{family}_{seed}"
                out.mkdir()
                print(f"{family} seed {seed}: generating {args.n}")
                save_batch(generate(args.n, seed, device), out, 0)
                m = metrics_for(out, real)
                fids.append(m["frechet_inception_distance"])
                if is_mean is None:
                    is_mean = m["inception_score_mean"]
                    is_std = m["inception_score_std"]
                print(f"  FID {fids[-1]:.2f}  IS {is_mean:.2f}±{is_std:.2f}")
            results[family] = {
                "fid": fids[0], "fid_all_seeds": fids,
                "fid_spread": (max(fids) - min(fids)) if len(fids) > 1 else None,
                "is_mean": is_mean, "is_std": is_std, "n": args.n}

    print(json.dumps(results, indent=2))
    Path("train/logs/evaluation.json").write_text(json.dumps(results, indent=2))

    for family, r in results.items():
        rows = db.select("runs", {"select": "id", "model_family": f"eq.{family}",
                                  "order": "created_at.desc", "limit": "1"})
        if not rows:
            print(f"no run row for {family}")
            continue
        note_extra = (f"; FID across seeds {SEEDS}: "
                      f"{[round(f, 2) for f in r['fid_all_seeds']]}"
                      if len(r["fid_all_seeds"]) > 1 else
                      "; FID single seed (each DDPM estimate costs "
                      f"{r['n']}x200 denoising steps)")
        db.update("runs", {"id": rows[0]["id"]},
                  {"fid": round(r["fid"], 3), "is_mean": round(r["is_mean"], 3),
                   "is_std": round(r["is_std"], 3)})
        print(f"updated run {rows[0]['id']} ({family}){note_extra}")


if __name__ == "__main__":
    main()
