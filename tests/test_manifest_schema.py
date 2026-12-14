"""Schema test on the provenance manifest: required fields, a hash that
matches the delivered PNG, and a signature that verifies offline and
breaks under tampering."""

from shared.images import b64_png_sha256
from shared.signing import MANIFEST_REQUIRED_FIELDS, verify_manifest


def test_manifest_schema_and_signature(client):
    resp = client.post("/sample_vae", json={"batch_size": 1, "seed": 99})
    assert resp.status_code == 200
    body = resp.json()
    manifest = body["provenance"][0]["manifest"]
    assert manifest is not None, "manifest missing (Supabase down?)"

    for field in MANIFEST_REQUIRED_FIELDS:
        assert field in manifest, f"manifest missing {field}"
    assert manifest["signature_alg"] == "Ed25519"
    assert manifest["model_family"] == "vae"
    # The manifest binds the exact bytes the customer received.
    assert manifest["sample_hash_sha256"] == b64_png_sha256(
        body["images_b64_png"][0])
    assert verify_manifest(manifest)

    tampered = dict(manifest)
    tampered["generation_seed"] = 123456789
    assert not verify_manifest(tampered)
