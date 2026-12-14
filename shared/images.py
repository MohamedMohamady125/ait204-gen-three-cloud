"""Image encoding helpers: tensors to base64 PNGs, hashes, 4 KB thumbnails."""

from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
from PIL import Image


def tensor_to_pil(t) -> Image.Image:
    """[1,H,W] or [H,W] float tensor in [0,1] -> grayscale PIL image."""
    arr = t.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray((arr * 255).astype(np.uint8), mode="L")


def pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_png_sha256(b64_png: str) -> str:
    """SHA-256 of the exact PNG bytes the customer receives."""
    return hashlib.sha256(base64.b64decode(b64_png)).hexdigest()


def thumbnail_b64(img: Image.Image, max_bytes: int = 4096) -> str | None:
    """Base64 PNG thumbnail guaranteed under max_bytes, or None if impossible.

    MNIST-sized grayscale PNGs compress far below 4 KB at 28x28; the loop
    guards the schema constraint rather than trusting it.
    """
    for side in (28, 24, 16, 12, 8):
        copy = img.copy()
        copy.thumbnail((side, side))
        b64 = pil_to_b64_png(copy)
        if len(b64) <= max_bytes:
            return b64
    return None
