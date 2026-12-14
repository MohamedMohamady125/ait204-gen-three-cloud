"""C2PA-style provenance manifests, signed with Ed25519.

A real C2PA implementation embeds a signed claim inside the asset file
(JUMBF box) with a certificate chain. This service keeps the same trust
shape at demo scale: a JSON claim that binds WHAT was generated
(sha-256 of the exact PNG bytes), BY WHAT (model family, run id,
checkpoint), HOW (seed, steps or latent summary), WHEN (UTC timestamp),
and BY WHOM (this service), signed over canonical JSON with Ed25519.
Anyone holding the published public key can verify the claim offline.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

from shared import config

CLAIM_GENERATOR = "gen-provenance-service/1.0 (CST-435 Product 7)"

MANIFEST_REQUIRED_FIELDS = (
    "claim_generator", "model_family", "run_id", "sample_hash_sha256",
    "generation_seed", "generation_parameters", "created_at_utc",
    "signature_alg", "signature_hex", "public_key_hex",
)


def _private_key() -> Ed25519PrivateKey:
    if not config.SIGNING_KEY_HEX:
        raise RuntimeError("PROVENANCE_SIGNING_KEY is not set")
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(config.SIGNING_KEY_HEX))


def public_key_hex() -> str:
    from cryptography.hazmat.primitives import serialization
    pub = _private_key().public_key()
    return pub.public_bytes(serialization.Encoding.Raw,
                            serialization.PublicFormat.Raw).hex()


def canonical_payload(manifest: dict) -> bytes:
    """The signed bytes: every field except the signature itself,
    serialized with sorted keys and no whitespace so verification is
    byte-exact for any JSON library."""
    unsigned = {k: v for k, v in manifest.items()
                if k not in ("signature_hex",)}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()


def build_manifest(*, model_family: str, run_id: str, sample_hash: str,
                   seed: int | None, parameters: dict) -> dict:
    manifest = {
        "claim_generator": CLAIM_GENERATOR,
        "model_family": model_family,
        "run_id": run_id,
        "sample_hash_sha256": sample_hash,
        "generation_seed": seed,
        "generation_parameters": parameters,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "signature_alg": "Ed25519",
        "public_key_hex": public_key_hex(),
    }
    signature = _private_key().sign(canonical_payload(manifest))
    manifest["signature_hex"] = signature.hex()
    return manifest


def verify_manifest(manifest: dict) -> bool:
    """Offline verification: exactly what a downstream consumer would run."""
    try:
        pub = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(manifest["public_key_hex"]))
        pub.verify(bytes.fromhex(manifest["signature_hex"]),
                   canonical_payload(manifest))
        return True
    except Exception:
        return False
