"""Determinism test on /sample_ddpm: a fixed seed and step count must
reproduce byte-identical PNGs; a different seed must not."""


def _hashes(client, seed):
    resp = client.post("/sample_ddpm", json={
        "batch_size": 2, "denoising_steps": 10, "seed": seed})
    assert resp.status_code == 200
    return [p["sample_hash"] for p in resp.json()["provenance"]]


def test_sample_ddpm_deterministic_under_fixed_seed(client):
    first = _hashes(client, 1234)
    second = _hashes(client, 1234)
    assert first == second


def test_sample_ddpm_changes_with_seed(client):
    assert _hashes(client, 1234) != _hashes(client, 4321)
