"""Supabase round-trip: a freshly generated sample's provenance manifest
can be retrieved by sample_id through the API, matches the sample row,
and verifies cryptographically. Cleans up after itself.

Skipped when SUPABASE_* env vars are not set (CI without secrets)."""

import os

import pytest
import requests

from shared import config
from shared.signing import verify_manifest

needs_supabase = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL")
         and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set")


def _delete(table: str, column: str, value: str) -> None:
    requests.delete(
        f"{config.SUPABASE_URL}/rest/v1/{table}",
        params={column: f"eq.{value}"},
        headers={"apikey": config.SUPABASE_SERVICE_ROLE_KEY,
                 "Authorization": f"Bearer {config.SUPABASE_SERVICE_ROLE_KEY}",
                 "Content-Profile": config.SUPABASE_SCHEMA},
        timeout=15)


@needs_supabase
def test_provenance_roundtrip_by_sample_id(client):
    resp = client.post("/sample_vae", json={"batch_size": 1, "seed": 424242})
    assert resp.status_code == 200
    prov = resp.json()["provenance"][0]
    assert prov["provenance_persisted"] is True
    sample_id = prov["sample_id"]
    try:
        fetched = client.get(f"/provenance/{sample_id}")
        assert fetched.status_code == 200
        row = fetched.json()
        assert row["sample_id"] == sample_id
        assert row["signature_alg"] == "Ed25519"
        manifest = row["signed_manifest_json"]
        assert manifest["sample_hash_sha256"] == prov["sample_hash"]
        assert verify_manifest(manifest), \
            "stored manifest fails offline Ed25519 verification"
        # The sample row joins back to a real run.
        joined = client.get("/samples", params={"limit": 5}).json()["samples"]
        mine = next(s for s in joined if s["id"] == sample_id)
        assert mine["runs"]["model_family"] == "vae"
    finally:
        _delete("provenance_manifests", "sample_id", sample_id)
        _delete("samples", "id", sample_id)
