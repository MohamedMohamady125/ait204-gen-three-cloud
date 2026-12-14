"""GenProvenance dashboard: compare a VAE and a DDPM on MNIST, with a
signed provenance trail behind every sample.

Boundary: this tier loads no model weights, holds no signing key, and
issues no SQL writes. Sampling crosses the network to FastAPI; the only
Supabase access here is read-only anon-key SELECTs. Outages surface as
errors, never as stale or fabricated samples.
"""

from __future__ import annotations

import base64
import io
import json
import os

import pandas as pd
import requests
import streamlit as st
from PIL import Image


def _secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.set_page_config(page_title="GenProvenance", page_icon="🖋️", layout="wide")
st.title("VAE vs DDPM, With Receipts")
st.caption("Two generative models on MNIST, their trade-offs measured, and "
           "every generated sample logged with a signed provenance manifest. "
           "All generation happens server-side; this page stores nothing.")


def api_post(path: str, payload: dict, timeout: int = 120):
    """(ok, data_or_message). Never raises, never fabricates."""
    try:
        resp = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except requests.RequestException as exc:
        return False, (f"The model service could not be reached "
                       f"({type(exc).__name__}). It may be cold-starting; "
                       "try again in about a minute.")
    if resp.status_code != 200:
        return False, f"API error {resp.status_code}: {resp.text[:300]}"
    return True, resp.json()


def api_get(path: str, params: dict | None = None, timeout: int = 60):
    try:
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=timeout)
    except requests.RequestException as exc:
        return False, f"The model service could not be reached ({type(exc).__name__})."
    if resp.status_code != 200:
        return False, f"API error {resp.status_code}: {resp.text[:300]}"
    return True, resp.json()


def supabase_get(table: str, params: dict):
    """Anon-key, read-only PostgREST query on the gen schema."""
    if not (SUPABASE_URL and SUPABASE_ANON_KEY):
        return False, "Supabase credentials are not configured."
    try:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/{table}", params=params,
            headers={"apikey": SUPABASE_ANON_KEY,
                     "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
                     "Accept-Profile": "gen"},
            timeout=30)
    except requests.RequestException as exc:
        return False, f"Supabase could not be reached ({type(exc).__name__})."
    if resp.status_code != 200:
        return False, f"Supabase error {resp.status_code}."
    return True, resp.json()


def b64_to_image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def show_grid(images_b64: list[str], cols: int = 8, width: int = 80):
    columns = st.columns(cols)
    for i, b64 in enumerate(images_b64):
        with columns[i % cols]:
            st.image(b64_to_image(b64), width=width)


def provenance_note(prov: list[dict]):
    persisted = sum(1 for p in prov if p.get("provenance_persisted"))
    if persisted == len(prov):
        st.caption(f"✍️ {persisted} sample(s) logged to Supabase with signed "
                   "Ed25519 manifests. See the Sample Audit tab.")
    else:
        st.warning(f"Only {persisted} of {len(prov)} samples were logged: "
                   "the audit trail is incomplete for this batch "
                   "(Supabase may be unreachable). The images are real, "
                   "but unlogged samples carry no provenance.")


(tab_concepts, tab_vae, tab_ddpm, tab_recon, tab_eval, tab_audit,
 tab_card) = st.tabs([
    "Concepts", "Sample from VAE", "Sample from DDPM", "Reconstruct",
    "Evaluation", "Sample Audit", "Provenance & Model Card"])


# --------------------------------------------------------------- Concepts
with tab_concepts:
    st.header("The ELBO, derived — and diffusion, in plain language")

    st.subheader("Why the VAE maximizes a bound, not the likelihood")
    st.markdown(
        "We want to maximize the log-evidence of the data under a latent "
        "variable model with prior $p(z)=\\mathcal N(0, I)$:")
    st.latex(r"\log p_\theta(x) = \log \int p_\theta(x \mid z)\, p(z)\, dz")
    st.markdown(
        "The integral is intractable, so introduce any approximate "
        "posterior $q_\\phi(z\\mid x)$ and multiply by "
        "$q_\\phi(z\\mid x)/q_\\phi(z\\mid x) = 1$ inside the integral:")
    st.latex(r"""
        \log p_\theta(x)
        = \log \mathbb{E}_{q_\phi(z \mid x)}
        \left[ \frac{p_\theta(x \mid z)\, p(z)}{q_\phi(z \mid x)} \right]
        \;\ge\;
        \mathbb{E}_{q_\phi(z \mid x)}
        \left[ \log \frac{p_\theta(x \mid z)\, p(z)}{q_\phi(z \mid x)} \right]
    """)
    st.markdown(
        "The inequality is Jensen's: $\\log$ is concave, so the log of an "
        "expectation is at least the expectation of the log. Splitting the "
        "fraction gives the two terms the training loop actually computes:")
    st.latex(r"""
        \mathrm{ELBO}(x) =
        \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\log p_\theta(x \mid z)\right]}_{\text{reconstruction (BCE)}}
        \;-\;
        \underbrace{D_{\mathrm{KL}}\!\left(q_\phi(z \mid x)\,\|\,p(z)\right)}_{\text{regularizer, analytic for Gaussians}}
    """)
    st.markdown(
        "The gap between $\\log p_\\theta(x)$ and the ELBO is exactly "
        "$D_{\\mathrm{KL}}(q_\\phi(z\\mid x)\\,\\|\\,p_\\theta(z\\mid x))$ "
        "— the bound is tight when the approximate posterior matches the "
        "true one. For Gaussian $q_\\phi$ the KL term has a closed form:")
    st.latex(r"""
        D_{\mathrm{KL}} = -\tfrac{1}{2} \sum_{j=1}^{d}
        \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)
    """)
    st.markdown(
        "**Worked check:** for one latent dimension with $\\mu = 0.5,\\ "
        "\\sigma^2 = 0.8$: $-\\tfrac12(1 + \\log 0.8 - 0.25 - 0.8) = "
        "-\\tfrac12(1 - 0.223 - 0.25 - 0.8) = 0.137$ nats — a small "
        "penalty, because that posterior is already close to "
        "$\\mathcal N(0,1)$. The reparameterization "
        "$z = \\mu + \\sigma \\epsilon$, $\\epsilon \\sim \\mathcal N(0,I)$ "
        "moves the randomness out of the graph so the gradient flows "
        "through $\\mu$ and $\\sigma$. This is why VAE samples are blurry: "
        "the model is rewarded for the *average* reconstruction under the "
        "posterior, and averages of digits are smooth.")

    st.subheader("Diffusion, forward and reverse, in plain language")
    st.markdown(
        "**Forward:** take a real image and add a little Gaussian noise, "
        "200 times, until nothing but noise is left. Nothing is learned; "
        "it is a fixed recipe, and a shortcut formula jumps to any step "
        "directly:")
    st.latex(r"x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon,"
             r"\qquad \epsilon \sim \mathcal N(0, I)")
    st.markdown(
        "**Reverse:** a network looks at a noisy image and the step number "
        "and predicts *which noise was added*. Training is nothing more "
        "than a mean-squared error on that guess. To generate, start from "
        "pure noise and repeatedly subtract the predicted noise, a little "
        "at a time — the Sample from DDPM tab animates exactly this. "
        "Fewer steps means faster but rougher denoising; the slider lets "
        "you feel that trade-off, and the trajectory shows the digit "
        "emerging from static. The price of the quality is paid in time: "
        "one network pass per step, against the VAE's single decoder pass.")


# ----------------------------------------------------------- Sample VAE
with tab_vae:
    st.header("Sample from the VAE")
    st.markdown("One decoder pass per batch. Try the interpolation: the "
                "latent space is smooth, so the walk between two digits "
                "morphs through plausible in-betweens.")

    c1, c2 = st.columns(2)
    with c1:
        n = st.slider("Batch size", 1, 32, 8, key="vae_n")
        seed = st.number_input("Seed (optional, for reproducibility)",
                               min_value=0, max_value=2**31 - 1, value=2026,
                               key="vae_seed")
        if st.button("Generate", type="primary", key="vae_go"):
            with st.spinner("Sampling server-side..."):
                ok, data = api_post("/sample_vae",
                                    {"batch_size": n, "seed": int(seed)})
            if not ok:
                st.error(data)
            else:
                st.session_state["vae_batch"] = data
    batch = st.session_state.get("vae_batch")
    if batch:
        show_grid(batch["images_b64_png"])
        st.caption(f"Server latency {batch['server_latency_ms']:.0f} ms for "
                   f"{len(batch['images_b64_png'])} images, seed "
                   f"{batch['seed']}.")
        provenance_note(batch["provenance"])

    st.subheader("Latent-space interpolation")
    c1, c2, c3 = st.columns(3)
    seed_a = c1.number_input("Seed A", 0, 2**31 - 1, 7, key="interp_a")
    seed_b = c2.number_input("Seed B", 0, 2**31 - 1, 99, key="interp_b")
    steps = c3.slider("Interpolation steps", 3, 12, 8, key="interp_steps")
    if st.button("Interpolate", key="interp_go"):
        import numpy as np
        rng_a = np.random.default_rng(int(seed_a))
        rng_b = np.random.default_rng(int(seed_b))
        za = rng_a.standard_normal(16)
        zb = rng_b.standard_normal(16)
        images, errors = [], 0
        progress = st.progress(0.0)
        for i in range(int(steps)):
            t = i / (int(steps) - 1)
            z = ((1 - t) * za + t * zb).tolist()
            ok, data = api_post("/sample_vae", {"latent": z})
            if ok:
                images.append(data["images_b64_png"][0])
            else:
                errors += 1
            progress.progress((i + 1) / int(steps))
        if errors:
            st.warning(f"{errors} of {steps} interpolation calls failed; "
                       "showing only the frames that really returned.")
        if images:
            show_grid(images, cols=int(steps))
            st.caption("Each frame is decoded server-side from the convex "
                       "combination (1−t)·z_A + t·z_B and logged with its "
                       "own manifest (explicit_latent: true).")


# ---------------------------------------------------------- Sample DDPM
with tab_ddpm:
    st.header("Sample from the DDPM")
    st.markdown("One network pass **per denoising step**. Drag the slider "
                "down and watch quality degrade as the schedule gets "
                "coarser — that is the sampling-speed trade-off, live.")

    c1, c2, c3 = st.columns(3)
    n = c1.slider("Batch size", 1, 8, 4, key="ddpm_n")
    steps = c2.slider("Denoising steps", 5, 200, 50, key="ddpm_steps",
                      help="The model was trained with a 200-step schedule; "
                      "fewer steps run a strided subsequence of it.")
    seed = c3.number_input("Seed (optional)", 0, 2**31 - 1, 2026,
                           key="ddpm_seed")
    if st.button("Generate", type="primary", key="ddpm_go"):
        with st.spinner(f"Running {steps} denoising steps server-side "
                        "(CPU; tens of seconds at high step counts)..."):
            ok, data = api_post("/sample_ddpm", {
                "batch_size": int(n), "denoising_steps": int(steps),
                "seed": int(seed), "return_trajectory": True})
        if not ok:
            st.error(data)
        else:
            st.session_state["ddpm_batch"] = data
    batch = st.session_state.get("ddpm_batch")
    if batch:
        show_grid(batch["images_b64_png"])
        st.caption(f"{batch['denoising_steps']} steps, seed {batch['seed']}, "
                   f"server latency {batch['server_latency_ms']:.0f} ms "
                   f"({batch['server_latency_ms']/batch['denoising_steps']:.0f} "
                   "ms per step).")
        provenance_note(batch["provenance"])
        if batch.get("trajectory_b64_png"):
            st.subheader("Denoising trajectory (first sample)")
            st.markdown("The model's running guess of the final image "
                        "(predicted x₀) as denoising progresses — static "
                        "becomes a digit:")
            show_grid(batch["trajectory_b64_png"],
                      cols=len(batch["trajectory_b64_png"]), width=64)
            frame = st.slider("Scrub the trajectory", 0,
                              len(batch["trajectory_b64_png"]) - 1,
                              0, key="traj_frame")
            st.image(b64_to_image(batch["trajectory_b64_png"][frame]),
                     width=160,
                     caption=f"frame {frame + 1} of "
                             f"{len(batch['trajectory_b64_png'])}")


# ------------------------------------------------------------ Reconstruct
with tab_recon:
    st.header("Upload an image, get the VAE's reconstruction")
    st.markdown("The upload is converted to 28×28 grayscale server-side. "
                "**Privacy:** only the SHA-256 hash of your upload is "
                "logged — never the image bytes.")
    up = st.file_uploader("PNG or JPEG", type=["png", "jpg", "jpeg"])
    if up is not None and st.button("Reconstruct", type="primary"):
        b64 = base64.b64encode(up.getvalue()).decode("ascii")
        with st.spinner("Reconstructing server-side..."):
            ok, data = api_post("/reconstruct_vae", {"image_b64_png": b64})
        if not ok:
            st.error(data)
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.image(up, width=160, caption="your upload")
            with c2:
                st.image(b64_to_image(data["reconstruction_b64_png"]),
                         width=160, caption="VAE reconstruction")
            st.caption(f"Input logged as hash "
                       f"`{data['input_hash_sha256'][:16]}…` only. "
                       f"Latency {data['server_latency_ms']:.0f} ms.")
            st.markdown("A digit-like upload reconstructs cleanly; anything "
                        "else gets pulled toward the nearest digit the "
                        "model knows — a visible demonstration that the "
                        "VAE models MNIST, not images in general.")


# -------------------------------------------------------------- Evaluation
with tab_eval:
    st.header("FID and Inception Score, side by side")
    ok, data = api_get("/metrics")
    if not ok:
        st.error(data)
    else:
        runs = data["runs"]
        if not runs:
            st.info("No runs recorded yet.")
        else:
            rows = []
            for r in runs:
                hp = r["hyperparameters"] or {}
                rows.append({
                    "model": r["model_family"],
                    "FID ↓": r["fid"],
                    "IS ↑ (mean ± std, 10 splits)":
                        (f"{r['is_mean']:.2f} ± {r['is_std']:.2f}"
                         if r["is_mean"] is not None else "—"),
                    "train time (s)": r["training_duration_seconds"],
                    "epochs": hp.get("epochs"),
                    "lr": hp.get("lr"),
                    "notes": (r.get("notes") or "")[:80],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)
            card = data["dataset_card"]
            st.caption(f"Protocol: {card['fid_protocol']}; "
                       f"{card['is_protocol']}. Lower FID is better; higher "
                       "IS is better. The VAE's FID is additionally "
                       "re-estimated under 3 sampling seeds (spread in the "
                       "run notes); the DDPM's is a single-seed estimate "
                       "because each re-estimate costs 1,024 × 200 "
                       "denoising steps — the cost is stated rather than "
                       "the uncertainty hidden.")

        st.subheader("Side-by-side gallery (fresh from both models)")
        if st.button("Draw 8 from each", type="primary"):
            with st.spinner("Sampling both models server-side..."):
                ok_v, v = api_post("/sample_vae",
                                   {"batch_size": 8, "seed": 11})
                ok_d, d = api_post("/sample_ddpm", {
                    "batch_size": 8, "denoising_steps": 100, "seed": 11})
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**VAE** (one decoder pass)")
                if ok_v:
                    show_grid(v["images_b64_png"], cols=4)
                    st.caption(f"{v['server_latency_ms']:.0f} ms total")
                else:
                    st.error(v)
            with c2:
                st.markdown("**DDPM** (100 denoising steps)")
                if ok_d:
                    show_grid(d["images_b64_png"], cols=4)
                    st.caption(f"{d['server_latency_ms']:.0f} ms total")
                else:
                    st.error(d)
            if ok_v and ok_d:
                st.markdown("Look at stroke edges: the VAE's are soft (the "
                            "ELBO rewards average reconstructions), the "
                            "DDPM's are crisp (it was only ever asked to "
                            "undo small noise steps). The latency captions "
                            "above are the other half of the story.")


# ------------------------------------------------------------ Sample Audit
with tab_audit:
    st.header("Sample Audit — straight from Supabase, read-only")
    st.markdown("This tab does **not** go through the API: it reads the "
                "`gen.samples` table with the anon key, which can only "
                "SELECT. What you see is what the service actually logged.")
    ok, rows = supabase_get("samples", {
        "select": "id,sample_hash,generation_seed,endpoint,"
                  "denoising_steps_or_latent_summary,thumbnail_b64,"
                  "server_latency_ms,created_at,runs(model_family)",
        "order": "created_at.desc", "limit": "30"})
    if not ok:
        st.error(rows)
    elif not rows:
        st.info("No samples logged yet. Generate something first.")
    else:
        table = pd.DataFrame([{
            "when": r["created_at"][:19].replace("T", " "),
            "model": (r.get("runs") or {}).get("model_family"),
            "endpoint": r["endpoint"],
            "seed": r["generation_seed"],
            "hash": r["sample_hash"][:16] + "…",
            "latency (ms)": r["server_latency_ms"],
            "sample_id": r["id"],
        } for r in rows])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.markdown("**Thumbnails** (≤4 KB each, the only pixels the "
                    "database ever stores):")
        thumbs = [r["thumbnail_b64"] for r in rows[:16] if r.get("thumbnail_b64")]
        if thumbs:
            show_grid(thumbs, cols=8, width=56)

        st.subheader("Inspect a signed manifest")
        chosen = st.selectbox("sample_id", [r["id"] for r in rows])
        if st.button("Fetch manifest"):
            ok_m, manifest = supabase_get("provenance_manifests", {
                "select": "signed_manifest_json,signature_alg,signed_at",
                "sample_id": f"eq.{chosen}"})
            if not ok_m:
                st.error(manifest)
            elif not manifest:
                st.warning("No manifest for that sample — if generation "
                           "happened during a Supabase outage, the sample "
                           "was never logged and carries no provenance.")
            else:
                m = manifest[0]
                st.json(m["signed_manifest_json"])
                st.caption(f"Signed {m['signed_at'][:19]} with "
                           f"{m['signature_alg']}. Verify offline against "
                           "the public key in the Provenance & Model Card "
                           "tab: the signature covers the canonical JSON "
                           "of every field except signature_hex.")


# ------------------------------------------------- Provenance & Model Card
with tab_card:
    st.header("Provenance & Model Card")
    ok, v = api_get("/version")
    if ok:
        st.markdown("**Provenance public key (Ed25519, hex):**")
        st.code(v["provenance_public_key_hex"])
        st.caption(f"Service `{v['service']}`, git `{v['git_sha']}`. "
                   "A downstream consumer verifies a manifest with this "
                   "key alone, offline.")
    else:
        st.warning(f"Could not fetch the live public key: {v}")

    st.markdown("""
### What a manifest proves — and what it does not

**A verifying manifest proves:** this exact PNG (byte-for-byte, by
SHA-256) was produced by this service's model run, with these
parameters, at this time — and nobody altered the claim since, because
the Ed25519 signature breaks under any edit.

**It does not prove:** that the image is "real" (the opposite: it
certifies the image is synthetic), that an image *without* a manifest
is fake, or that the service's own clock and logs were honest. The
signature moves trust from the pixels to the key holder; it does not
remove it.

**To verify, a stranger needs:** the manifest JSON, the public key
above (fetched from a channel they trust), and ~five lines of code:
re-serialize every field except `signature_hex` as sorted-key compact
JSON, and check the Ed25519 signature over those bytes. Then hash the
PNG they were handed and compare it to `sample_hash_sha256`.

### Model card

| | VAE | DDPM |
|---|---|---|
| Architecture | conv encoder/decoder, 16-dim latent | UNet (32 base ch), sinusoidal time embedding |
| Objective | ELBO (BCE + analytic KL) | ε-prediction MSE (Ho et al. 2020) |
| Schedule | — | 200 steps, linear β 1e-4 → 0.02 |
| Sampling cost | 1 decoder pass | 1 UNet pass per step |
| Training data | MNIST train split (60,000) | MNIST train split (60,000) |

**Intended use:** education — showing non-experts how generative
models differ and how provenance works. **Out of scope:** generating
anything presented as a real document or handwriting; the dataset is
digits, and outputs are 28×28 grayscale.

**Limitations:** MNIST is a toy domain; FID/IS on MNIST use an
Inception network trained on natural images, so treat the absolute
numbers as comparative, not canonical. Samples are logged with hashes
and ≤4 KB thumbnails only.

**Data persisted / not persisted:**

| Persisted | Never persisted |
|---|---|
| SHA-256 of each generated PNG | full-resolution generated images |
| generation seed and parameters | uploaded images (hash only) |
| ≤4 KB thumbnail | user identity (no accounts, no IPs in our tables) |
| signed manifest, latency | the signing private key (API env only) |
""")
