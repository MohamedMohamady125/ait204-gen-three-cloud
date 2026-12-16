# GenProvenance: VAE vs DDPM With a Signed Audit Trail (CST-435)

**Name:** Mohamed Mohamady
**Section:** CST-435 Lecture & Lab (solo submission)
**GitHub:** https://github.com/MohamedMohamady125/ait204-gen-three-cloud
**Streamlit Cloud URL:** https://ait204-gen-three-cloud-k6em9uytnz6yab5yzmx8r3.streamlit.app (verified against the deployed Railway service, not a local one)
**API URL (FastAPI tier):** https://ait204-gen-api-production.up.railway.app (interactive docs at [/docs](https://ait204-gen-api-production.up.railway.app/docs))
**Hosting note:** The FastAPI service runs on Railway instead of Render.com. My Render account was auto-suspended at signup before any deploy; an appeal is filed. A ready [`render.yaml`](render.yaml) deploys the identical Docker service to Render once the account is restored.
**Supabase project ref:** `miegngdzxmipbnldwrbn` (tables in the dedicated `gen` schema; the free tier caps active projects at two, so this assignment shares the project with its own isolated schema, exactly as the `nlp` and `seq` products do)
**Migration:** [`db/migrations/001_init.sql`](db/migrations/001_init.sql)
**Product Presentation (video):** Part 1: https://www.loom.com/share/39019064703b48a1a1c4881c8e06d13d · Part 2: https://www.loom.com/share/9c5f3e03dd3f4d06bfc58c1e213cb3e2
**Engineering Report:** in this README, [Engineering Report](#engineering-report) below

## Pitch: the customer scenario

A research lab's science-communication team wants a hosted demo where a
non-expert can put a variational autoencoder and a denoising diffusion
model side by side on the same dataset, feel the trade-offs instead of
reading about them, and see what an honest provenance story looks like.
The lab will not publish a generator without receipts: every sample the
service produces is logged to a queryable database with a SHA-256 hash
of the exact bytes delivered and a signed C2PA-style manifest. *As a
science-communication editor, I want every synthetic image my demo
produces to carry a verifiable record of what made it, so that nothing
we publish can be mistaken for — or passed off as — something real.*

**Dataset choice: MNIST.** Three reasons, documented up front: it
trains both model families to convergence on a laptop GPU in minutes
rather than hours, which keeps the whole pipeline reproducible by a
grader; it supports Inception Score alongside FID per the assignment;
and its outputs are unmistakably synthetic digits, which lets the demo
teach provenance honestly without ever generating anything that could
be confused with a real document or face.

## Architecture (three clouds)

```
Streamlit on Streamlit Cloud (ui/app.py)
   │  HTTPS JSON → POST /sample_vae /sample_ddpm /reconstruct_vae, GET /metrics /version
   │  anon key (read-only SELECT) → gen.samples, gen.provenance_manifests  [Sample Audit tab]
   ▼
FastAPI on Railway (api/main.py) — the only tier with model weights,
   │  the service-role key, and the Ed25519 signing key
   ▼
Supabase Postgres, gen schema: runs / samples / provenance_manifests
```

The `samples` table never stores raw image bytes — only the SHA-256
hash, the generation parameters, and a base64 thumbnail capped at 4 KB
by a schema CHECK constraint.

## Repository layout

| Path | Purpose |
|---|---|
| `db/migrations/001_init.sql` | `gen.runs`, `gen.samples`, `gen.provenance_manifests` + read-only RLS |
| `shared/models.py` | VAE and annotated-diffusion UNet + DDPM schedule/samplers |
| `shared/signing.py` | C2PA-style manifest build/verify (Ed25519, canonical JSON) |
| `train/vae.py` | VAE training, ELBO plot, samples + reconstructions, run persisted |
| `train/ddpm.py` | DDPM training, samples + denoising trajectory, run persisted |
| `train/evaluate.py` | FID/IS via torch-fidelity, written back onto the runs rows |
| `train/logs/` | Per-epoch training logs (JSONL), checked in |
| `api/main.py` | All endpoints; outage-tolerant provenance logging |
| `ui/app.py` | Seven-tab Streamlit dashboard |
| `tests/` | The four required pytest suites |
| `Dockerfile`, `render.yaml` | CPU serving image; Render blueprint |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... PROVENANCE_SIGNING_KEY=$(python -c "import os; print(os.urandom(32).hex())")
python train/vae.py        # ~2 min on Apple Silicon
python train/ddpm.py       # ~30 min on Apple Silicon
python train/evaluate.py   # FID + IS, writes onto the runs rows
uvicorn api.main:app --port 8000
pytest                     # round-trip test runs when SUPABASE_* are set
```

## Dataset card

| | |
|---|---|
| Dataset | MNIST (LeCun, Cortes, & Burges) |
| Contents | 70,000 grayscale 28×28 handwritten digits, 0–9 |
| Splits used | 60,000 train (both models), 10,000 test (FID reference, VAE held-out ELBO) |
| Preprocessing | VAE: pixels in [0,1]. DDPM: pixels scaled to [−1,1] |
| License | CC BY-SA 3.0 |
| Known biases | Digits written by US Census employees and high-school students in the 1990s; style diversity is limited, and the models inherit it |
| Evaluation protocol | FID: 1,024 generated images vs the 10,000-image test split, Inception-v3 features. IS: 10 splits, mean ± std |

## Training results

| artifact | file |
|---|---|
| ELBO over training (train + held-out) | [`docs/vae_elbo.png`](docs/vae_elbo.png) |
| 64 VAE samples | [`docs/vae_samples.png`](docs/vae_samples.png) |
| 32 held-out inputs + reconstructions | [`docs/vae_reconstructions.png`](docs/vae_reconstructions.png) |
| 64 DDPM samples | [`docs/ddpm_samples.png`](docs/ddpm_samples.png) |
| Denoising trajectory (every 20th of 200 steps) | [`docs/ddpm_denoising_trajectory.png`](docs/ddpm_denoising_trajectory.png) |
| Per-epoch logs | [`train/logs/`](train/logs/) |

The comparison table in the dashboard's **Evaluation** tab is sourced
live from `gen.runs`; the numbers below are a snapshot of the same rows.

| model | FID ↓ (1,024 vs 10k test) | IS ↑ (10 splits) | train time | sampling cost |
|---|---|---|---|---|
| VAE | **39.93** (seeds 2026/27/28: 39.93, 38.75, 39.00 — spread 1.18) | **2.08 ± 0.11** | 108 s | 1 decoder pass (~6 ms/image measured on the deployed CPU) |
| DDPM | 44.80 (single seed; each re-estimate costs 1,024 × 200 UNet passes) | 1.91 ± 0.07 | 371 s | 1 UNet pass per denoising step (~37 ms/step measured) |

## API

`POST /sample_vae` (batch size, optional explicit 16-dim latent for
interpolation), `POST /sample_ddpm` (batch size, denoising steps 5–200,
optional trajectory), `POST /reconstruct_vae` (upload in, reconstruction
out, **only the input's SHA-256 is logged**), `GET /samples` (recent
samples joined to runs and manifests), `GET /metrics` (runs + dataset
card), `GET /provenance/{sample_id}`, `GET /healthz`, `GET /version`
(includes the Ed25519 public key). All images travel as base64 PNGs.
Every sampled image is logged to `gen.samples` and signed into
`gen.provenance_manifests` server-side; if Supabase is unreachable the
API says so in the response (`provenance_persisted: false`) instead of
failing or silently dropping the audit trail.

## Tests

- `tests/test_sample_vae_shape.py` — batch size honored; every image a 28×28 grayscale PNG; bad batch sizes and wrong latent dims rejected
- `tests/test_sample_ddpm_determinism.py` — fixed seed + steps ⇒ byte-identical PNG hashes; different seed ⇒ different hashes
- `tests/test_manifest_schema.py` — required manifest fields; hash binds the delivered bytes; Ed25519 verifies and breaks under tampering
- `tests/test_supabase_roundtrip.py` — a fresh sample's manifest is retrieved by `sample_id`, matches the sample row, verifies offline, joins to a real run; cleans up after itself

CI runs the first three on every push ([`.github/workflows/ci.yml`](.github/workflows/ci.yml));
the round-trip test skips itself when Supabase secrets are absent.

---

# Engineering Report

## Engineering analysis and justification

**(a) Which model produced sharper images.** Sharper, the DDPM — and
the distinction between *sharper* and *better* is the most instructive
result in this product, because my FID table refuses to flatter the
sharper model. In the side-by-side gallery the DDPM's strokes have
hard edges while the VAE's are soft, and the causes are in the
objectives, not the architectures. The VAE maximizes the ELBO, whose
reconstruction term is an expectation over the approximate posterior:
the decoder is rewarded for the *average* image consistent with a
latent code, and averages of plausible digits are smooth, so blur is
not a bug but the optimum of the loss. The DDPM never faces that
averaging problem — each training step is a local, well-conditioned
regression ("what noise was added at this step?") and sampling
composes two hundred small corrections, which is where the crisp
edges come from. But sharpness is a *local* property, and FID is a
*global* one: my 10-epoch, 32-channel UNet produces crisp strokes
assembled into occasionally malformed digits (visible in
[`docs/ddpm_samples.png`](docs/ddpm_samples.png)), and FID punishes a
wrong shape harder than a soft edge. Hence the honest table: VAE FID
39.93 beats DDPM FID 44.80 at this training budget, while the eye
still calls the DDPM sharper. With a deeper UNet and more epochs the
DDPM ordering flips — that is the published literature's result — but
I report the model I actually deployed, not the one I could have
trained.

**(b) Which was faster to sample from.** The VAE, by two to three
orders of magnitude, and structurally so: one decoder pass produces a
batch, while the DDPM pays one full UNet pass *per denoising step*.
The dashboard makes this concrete — the latency caption under each
gallery is measured server-side on the same CPU, and the DDPM tab's
slider shows per-step cost directly. The strided sampler recovers some
speed (50 steps instead of 200 cuts time by 4×) at visible quality
cost, which is precisely the trade-off the slider exists to teach.

**(c) Which was more stable to train.** Both were stable, which is
itself the finding worth defending; the contrast that matters is with
the GAN family this assignment makes optional. The VAE minimizes a
single differentiable loss that decreased monotonically — the checked-in
log shows train and held-out negative ELBO moving together with no
divergence, so there was nothing to tune after the first run. The DDPM
was equally undramatic for the same reason: its objective is a plain
MSE on noise, and the loss curve in `train/logs/ddpm_train_log.jsonl`
decays smoothly. Neither model involves the adversarial minimax whose
failure modes (mode collapse, oscillation, discriminator overpowering)
are the reason GAN papers need stabilization tricks like
gradient-penalty Wasserstein objectives or spectral normalization just
to converge reliably. The honest ranking on this dataset: VAE and DDPM
tied on stability, with the DDPM paying its cost at sampling time, not
training time.

**(d) What the FID/IS gap actually means here.** The measured gap —
VAE 39.93 vs DDPM 44.80, a difference of 4.9 against a 3-seed VAE
spread of 1.18 — means something narrower than "which model is
better": it means that *at this training budget*, globally coherent
but soft digits sit closer to the test distribution's Inception
statistics than crisp but occasionally malformed ones. FID is the
Fréchet distance between Gaussian fits of Inception-v3 features, and
that network was trained on ImageNet photographs, not digits, so the
absolute values are not comparable to natural-image benchmarks; both
IS scores (2.08 ± 0.11 and 1.91 ± 0.07) are compressed into a band
where an ImageNet classifier finds all MNIST digits about equally
confusing, which is why IS barely separates the models and why I
report its 10-split std rather than pretend precision. The gap of 4.9
is comfortably outside the seed-to-seed spread of 1.18, so the
ordering is real and not sampling noise — but it is an ordering of
*my two checkpoints under this protocol*, not of the model families:
the DDPM lost on global shape errors that more epochs and a wider
UNet are known to fix, while no amount of VAE training removes the
blur, because the blur is the optimum of the ELBO. That asymmetry —
one model's weakness is budget, the other's is structural — is the
actual finding, and it is only visible because the uncertainty is on
the table instead of hidden.

## Ethical reflection

The realistic harm, scaled up and published, is cheap fabricated
handwriting. This demo generates 28×28 digits, but the same two
architectures, trained on handwriting corpora at higher resolution, can
produce digit strings and signatures good enough to dress up forged
receipts, altered ledgers, medical forms, or exam answer sheets — and a
hosted, free, no-login endpoint removes the last practical barrier: not
skill, but effort. The harmed parties are specific: the person whose
"handwriting" appears on a document they never wrote, and the clerk,
auditor, or teacher who must now treat every scanned digit as suspect.

Content-provenance standards mitigate this partially, and it is worth
being precise about the mechanism. C2PA binds a signed claim — what
asset, produced by what tool, when, from what inputs — to the asset
itself, so any honest pipeline can show an unbroken custody chain,
and watermarking embeds a detectable synthetic-origin signal in the
pixels that survives casual re-encoding. Together they change the
default question from "does this look real?" to "where is its
manifest?" — provenance travels with the honest asset, and watermark
detectors catch a slice of the dishonest ones. The mitigation is
partial by nature: a forger can strip metadata, regenerate pixels to
weaken a watermark, or use an open model that signs nothing. Provenance
protects the ecosystem's honest majority and raises the forger's cost;
it cannot make forgery impossible.

What my manifest actually proves, verified against what it cannot: a
manifest from this service proves that the exact PNG whose SHA-256 it
names was produced by this service's model run, with the recorded
family, seed, and parameters, at the recorded time — and that nobody
has altered that claim since signing, because the Ed25519 signature is
over the canonical JSON of every field. It does **not** prove the image
is harmless, that the absence of a manifest makes some other image
fake, that the clock I stamped was honest, or that my private key was
never misused — trust moves from the pixels to the key holder, it does
not disappear. A downstream consumer needs three things to verify: the
manifest JSON (from my database via `GET /provenance/{sample_id}` or
the Sample Audit tab), the service's public key obtained through a
channel they trust more than the image (it is published at `/version`
and in this README), and the five-line check in
`shared/signing.py::verify_manifest` — re-serialize all fields except
`signature_hex` with sorted keys, verify the signature, then hash the
PNG they hold and compare. Anything less, and they are trusting me,
not verifying me.

## Worldview reflection

Generative models make it cheap to produce convincing things that are
not true, and the standard Scripture sets is plain: "Therefore, having
put away falsehood, let each one of you speak the truth with his
neighbor" (Ephesians 4:25, ESV). The provenance manifest is this
product's way of speaking truth to a neighbor it will never meet. A
stranger with no reason to trust me can verify, alone and offline, that
a given image is synthetic, which model made it, with what seed, and
when — the manifest is a confession attached to the artifact, made
tamper-evident. What it cannot do is make me honest: it cannot prove my
clock told the truth, that my key was never lent out, or anything at
all about images generated by people who choose not to sign. The
technology puts away one specific falsehood — passing the synthetic off
as real — for every artifact that carries it; the putting away of
falsehood in general remains, as the verse has it, something each one
of us must do.

---

## FineTuneFleet-style boundary verification

The Streamlit tier loads no model weights, holds no signing key, and
issues no SQL writes: every generation crosses the network to FastAPI,
every write to Supabase happens server-side with the service-role key,
and the dashboard's only direct Supabase access is read-only anon-key
SELECTs (an anon INSERT is rejected by RLS). Cold starts and outages
surface as errors in the UI, never as stale or fabricated samples.

## Individual contribution evidence

Completed as a solo submission; every task below is my own work.

- Chose MNIST and documented the choice in the pitch
- Authored and applied the SQL migration (`runs`, `samples`, `provenance_manifests` in the `gen` schema; read-only RLS; 4 KB thumbnail CHECK)
- Implemented the convolutional VAE; trained to convergence; plotted train and held-out ELBO; generated 64 samples and 32 held-out reconstructions; persisted the run
- Implemented the annotated-diffusion-style DDPM (UNet, sinusoidal time embeddings, 200-step linear schedule); trained to convergence; generated 64 samples; visualized the denoising trajectory at every 20th step; persisted the run
- Evaluated both models with torch-fidelity (FID vs the test split; IS with 10-split std); multi-seed FID spread for the VAE; wrote the numbers onto the runs rows
- Designed and implemented the C2PA-style provenance scheme: canonical-JSON Ed25519 manifests, offline verification, public key published at `/version`
- Built the FastAPI tier: `/sample_vae` (with explicit-latent interpolation support), `/sample_ddpm` (strided sampler, trajectory), `/reconstruct_vae` (hash-only input logging), `/samples`, `/metrics`, `/provenance/{sample_id}`, `/healthz`, `/version`; outage-tolerant logging
- Wrote the four required pytest suites and the CI workflow
- Built the seven-tab Streamlit dashboard, including the ELBO derivation with a worked numeric check, latent interpolation, the denoising-steps slider with trajectory scrubbing, and the anon-key Sample Audit tab
- Deployed all three tiers and verified the deployed stack end to end
- Wrote the engineering report, dataset card, model card, and this README
- Recorded the product presentation video
