"""Shape test on /sample_vae: the batch size is honored and every image
decodes to a 28x28 grayscale PNG."""

import base64
import io

from PIL import Image


def test_sample_vae_shape(client):
    resp = client.post("/sample_vae", json={"batch_size": 5, "seed": 7})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["images_b64_png"]) == 5
    for b64 in body["images_b64_png"]:
        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert img.size == (28, 28)
        assert img.mode == "L"


def test_sample_vae_rejects_bad_batch(client):
    assert client.post("/sample_vae", json={"batch_size": 0}).status_code == 422
    assert client.post("/sample_vae", json={"batch_size": 500}).status_code == 422


def test_sample_vae_explicit_latent(client):
    resp = client.post("/sample_vae", json={"latent": [0.0] * 16})
    assert resp.status_code == 200
    assert len(resp.json()["images_b64_png"]) == 1
    assert client.post("/sample_vae",
                       json={"latent": [0.0] * 3}).status_code == 422
