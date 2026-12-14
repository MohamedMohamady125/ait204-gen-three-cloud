"""GenProvenance API: serves the trained VAE and DDPM, logs every sample
to Supabase with a SHA-256 hash and a signed C2PA-style manifest.

Boundary: this is the only tier that writes to Supabase (service-role key)
and the only tier that holds the signing key. A Supabase outage degrades
responses (provenance_persisted=false) instead of failing them.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import time
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from shared import config, db
from shared.images import (b64_png_sha256, pil_to_b64_png, tensor_to_pil,
                           thumbnail_b64)
from shared.models import VAE, Diffusion, UNet
from shared.signing import build_manifest, public_key_hex

app = FastAPI(title="GenProvenance API",
              description="VAE vs DDPM with signed provenance (CST-435)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

DEVICE = "cpu"  # Railway free tier
_vae: Optional[VAE] = None
_unet: Optional[UNet] = None
_diffusion = Diffusion(device=DEVICE)
_runs: dict[str, str] = {}  # model_family -> run id


def load_models() -> None:
    global _vae, _unet
    vae = VAE(16)
    vae.load_state_dict(torch.load(config.MODELS_DIR / "vae.pt",
                                   map_location=DEVICE))
    vae.eval()
    unet = UNet(32)
    unet.load_state_dict(torch.load(config.MODELS_DIR / "ddpm.pt",
                                    map_location=DEVICE))
    unet.eval()
    _vae, _unet = vae, unet


def serving_run_id(family: str) -> Optional[str]:
    """Latest run row per family, cached. None when Supabase is down."""
    if family in _runs:
        return _runs[family]
    try:
        rows = db.select("runs", {"select": "id",
                                  "model_family": f"eq.{family}",
                                  "order": "created_at.desc", "limit": "1"})
    except db.SupabaseUnavailable:
        return None
    if rows:
        _runs[family] = rows[0]["id"]
        return rows[0]["id"]
    return None


@app.on_event("startup")
def _startup() -> None:
    load_models()


def log_sample(*, family: str, endpoint: str, b64_png: str, seed: Optional[int],
               parameters: dict, latency_ms: float,
               thumbnail: Optional[str]) -> dict:
    """Insert the sample row and its signed manifest. Never raises: a
    Supabase outage is reported in the response, not hidden behind a 500."""
    run_id = serving_run_id(family)
    sample_hash = b64_png_sha256(b64_png)
    out = {"sample_id": None, "sample_hash": sample_hash, "run_id": run_id,
           "provenance_persisted": False, "manifest": None}
    if run_id is None:
        out["provenance_error"] = "Supabase unreachable: sample not logged"
        return out
    manifest = build_manifest(model_family=family, run_id=run_id,
                              sample_hash=sample_hash, seed=seed,
                              parameters=parameters)
    out["manifest"] = manifest
    try:
        sample = db.insert("samples", {
            "run_id": run_id, "sample_hash": sample_hash,
            "generation_seed": seed,
            "denoising_steps_or_latent_summary": parameters,
            "thumbnail_b64": thumbnail, "endpoint": endpoint,
            "server_latency_ms": round(latency_ms, 1)})
        db.insert("provenance_manifests", {
            "sample_id": sample["id"], "signed_manifest_json": manifest,
            "signature_alg": "Ed25519"})
        out["sample_id"] = sample["id"]
        out["provenance_persisted"] = True
    except db.SupabaseUnavailable as exc:
        out["provenance_error"] = str(exc)
    return out


class SampleVAERequest(BaseModel):
    batch_size: int = Field(8, ge=1, le=64)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    latent: Optional[list[float]] = Field(
        None, description="Optional 16-dim latent vector; batch_size is "
        "ignored and exactly this latent is decoded (interpolation support)")


class SampleDDPMRequest(BaseModel):
    batch_size: int = Field(4, ge=1, le=16)
    denoising_steps: int = Field(50, ge=5, le=200)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    return_trajectory: bool = Field(
        False, description="Also return the predicted-x0 trajectory of the "
        "first sample, one frame per ~10% of the schedule")


class ReconstructRequest(BaseModel):
    image_b64_png: str = Field(..., description="Base64 PNG, any size; "
                               "converted to 28x28 grayscale")


@app.post("/sample_vae")
def sample_vae(req: SampleVAERequest):
    if _vae is None:
        raise HTTPException(503, "model not loaded")
    start = time.time()
    seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "big") % (2**31)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if req.latent is not None:
            if len(req.latent) != _vae.latent_dim:
                raise HTTPException(422, f"latent must have {_vae.latent_dim} dims")
            z = torch.tensor([req.latent], dtype=torch.float32)
        else:
            z = torch.randn(req.batch_size, _vae.latent_dim, generator=g)
        imgs = _vae.decode(z)
    latency = (time.time() - start) * 1000
    images, logs = [], []
    for i in range(imgs.size(0)):
        pil = tensor_to_pil(imgs[i])
        b64 = pil_to_b64_png(pil)
        params = {"latent_dim": _vae.latent_dim,
                  "latent_summary": {"norm": round(float(z[i].norm()), 3),
                                     "mean": round(float(z[i].mean()), 3)},
                  "explicit_latent": req.latent is not None}
        logs.append(log_sample(family="vae", endpoint="/sample_vae",
                               b64_png=b64, seed=seed, parameters=params,
                               latency_ms=latency / imgs.size(0),
                               thumbnail=thumbnail_b64(pil)))
        images.append(b64)
    return {"model_family": "vae", "seed": seed, "images_b64_png": images,
            "server_latency_ms": round(latency, 1), "provenance": logs}


@app.post("/sample_ddpm")
def sample_ddpm(req: SampleDDPMRequest):
    if _unet is None:
        raise HTTPException(503, "model not loaded")
    start = time.time()
    seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "big") % (2**31)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    with torch.no_grad():
        imgs, trajectory = _diffusion.sample(
            _unet, req.batch_size, steps=req.denoising_steps, generator=gen,
            trajectory_every=max(req.denoising_steps // 10, 1)
            if req.return_trajectory else None)
    latency = (time.time() - start) * 1000
    images, logs = [], []
    for i in range(imgs.size(0)):
        pil = tensor_to_pil(imgs[i])
        b64 = pil_to_b64_png(pil)
        params = {"denoising_steps": req.denoising_steps,
                  "timesteps_trained": _diffusion.timesteps,
                  "sampler": "strided DDPM ancestral"}
        logs.append(log_sample(family="ddpm", endpoint="/sample_ddpm",
                               b64_png=b64, seed=seed, parameters=params,
                               latency_ms=latency / imgs.size(0),
                               thumbnail=thumbnail_b64(pil)))
        images.append(b64)
    out = {"model_family": "ddpm", "seed": seed,
           "denoising_steps": req.denoising_steps,
           "images_b64_png": images,
           "server_latency_ms": round(latency, 1), "provenance": logs}
    if trajectory is not None:
        out["trajectory_b64_png"] = [
            pil_to_b64_png(tensor_to_pil(frame[0])) for frame in trajectory]
    return out


@app.post("/reconstruct_vae")
def reconstruct_vae(req: ReconstructRequest):
    if _vae is None:
        raise HTTPException(503, "model not loaded")
    start = time.time()
    try:
        raw = base64.b64decode(req.image_b64_png)
        pil_in = Image.open(io.BytesIO(raw)).convert("L").resize((28, 28))
    except Exception:
        raise HTTPException(422, "image_b64_png is not a decodable image")
    import numpy as np
    x = torch.tensor(np.array(pil_in), dtype=torch.float32)[None, None] / 255.0
    with torch.no_grad():
        recon, mu, logvar = _vae(x)
    latency = (time.time() - start) * 1000
    pil_out = tensor_to_pil(recon[0])
    b64_out = pil_to_b64_png(pil_out)
    # Privacy: only the SHA-256 of the uploaded input is logged, never bytes.
    input_hash = b64_png_sha256(req.image_b64_png)
    params = {"input_hash_sha256": input_hash, "operation": "reconstruction",
              "posterior_mu_norm": round(float(mu.norm()), 3)}
    log = log_sample(family="vae", endpoint="/reconstruct_vae",
                     b64_png=b64_out, seed=None, parameters=params,
                     latency_ms=latency, thumbnail=thumbnail_b64(pil_out))
    return {"reconstruction_b64_png": b64_out, "input_hash_sha256": input_hash,
            "server_latency_ms": round(latency, 1), "provenance": log}


@app.get("/samples")
def recent_samples(limit: int = 24):
    try:
        rows = db.select("samples", {
            "select": "id,sample_hash,generation_seed,"
                      "denoising_steps_or_latent_summary,thumbnail_b64,"
                      "endpoint,server_latency_ms,created_at,"
                      "runs(model_family,fid,is_mean),"
                      "provenance_manifests(id,signature_alg,signed_at)",
            "order": "created_at.desc", "limit": str(min(limit, 100))})
    except db.SupabaseUnavailable as exc:
        raise HTTPException(503, f"experiment store unreachable: {exc}")
    return {"samples": rows}


@app.get("/metrics")
def metrics():
    try:
        rows = db.select("runs", {
            "select": "id,model_family,hyperparameters,fid,is_mean,is_std,"
                      "training_duration_seconds,notes,created_at",
            "order": "created_at.asc"})
    except db.SupabaseUnavailable as exc:
        raise HTTPException(503, f"experiment store unreachable: {exc}")
    return {"runs": rows,
            "dataset_card": {
                "name": "MNIST", "size": "60,000 train / 10,000 test",
                "content": "28x28 grayscale handwritten digits 0-9",
                "license": "CC BY-SA 3.0 (LeCun et al.)",
                "fid_protocol": "FID vs the 10,000-image test split, "
                                "1,024 generated samples, Inception-v3",
                "is_protocol": "Inception Score, 10 splits, mean±std"}}


@app.get("/provenance/{sample_id}")
def provenance(sample_id: str):
    try:
        rows = db.select("provenance_manifests", {
            "select": "sample_id,signed_manifest_json,signature_alg,signed_at",
            "sample_id": f"eq.{sample_id}"})
    except db.SupabaseUnavailable as exc:
        raise HTTPException(503, f"experiment store unreachable: {exc}")
    if not rows:
        raise HTTPException(404, "no manifest for that sample_id")
    return rows[0]


@app.get("/healthz")
def healthz():
    supabase_ok = True
    try:
        db.select("runs", {"select": "id", "limit": "1"})
    except db.SupabaseUnavailable:
        supabase_ok = False
    return {"status": "ok" if (_vae and _unet) else "degraded",
            "models_loaded": bool(_vae and _unet), "supabase": supabase_ok}


@app.get("/version")
def version():
    sha = os.environ.get("GIT_SHA")
    if not sha:
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            sha = "unknown"
    return {"service": "gen-provenance-api", "git_sha": sha,
            "signature_alg": "Ed25519",
            "provenance_public_key_hex": public_key_hex(),
            "verification": "see shared/signing.py verify_manifest: "
                            "Ed25519 over canonical JSON without signature_hex"}
