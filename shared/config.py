"""Environment-driven configuration shared by training, API, and tests."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
# PostgREST schema profile: every table this product owns lives in `gen`.
SUPABASE_SCHEMA = os.environ.get("SUPABASE_SCHEMA", "gen")

# Ed25519 private key (hex, 32 bytes) used to sign provenance manifests.
# Generated once; the public key is published by /version and in the README.
SIGNING_KEY_HEX = os.environ.get("PROVENANCE_SIGNING_KEY", "")

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
