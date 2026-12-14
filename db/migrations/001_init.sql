-- GenProvenance schema: VAE vs DDPM runs, hashed samples, signed provenance.
-- Lives in its own `gen` schema inside the shared free-tier Supabase project
-- (the free tier caps active projects at two; nlp and seq share it the same way).

create schema if not exists gen;

-- One row per training run (and one per evaluation-bearing model family).
create table if not exists gen.runs (
    id uuid primary key default gen_random_uuid(),
    model_family text not null check (model_family in ('vae', 'ddpm', 'gan')),
    hyperparameters jsonb not null,
    fid double precision,
    is_mean double precision,
    is_std double precision,
    training_duration_seconds double precision,
    train_log_path text,
    checkpoint_path text,
    notes text,
    created_at timestamptz not null default now()
);

-- One row per generated or reconstructed sample. Never raw image bytes:
-- a SHA-256 hash, the generation parameters, and a <=4 KB base64 thumbnail.
create table if not exists gen.samples (
    id uuid primary key default gen_random_uuid(),
    run_id uuid not null references gen.runs(id),
    sample_hash text not null,
    generation_seed bigint,
    denoising_steps_or_latent_summary jsonb not null,
    thumbnail_b64 text check (thumbnail_b64 is null or length(thumbnail_b64) <= 4096),
    endpoint text not null,
    server_latency_ms double precision,
    created_at timestamptz not null default now()
);

-- One signed C2PA-style manifest per sample.
create table if not exists gen.provenance_manifests (
    id uuid primary key default gen_random_uuid(),
    sample_id uuid not null references gen.samples(id) unique,
    signed_manifest_json jsonb not null,
    signature_alg text not null default 'Ed25519',
    signed_at timestamptz not null default now()
);

create index if not exists samples_created_at_idx on gen.samples (created_at desc);
create index if not exists samples_run_id_idx on gen.samples (run_id);

-- Read-only exposure to the anon key: SELECT only, no writes.
grant usage on schema gen to anon, authenticated, service_role;
grant select on all tables in schema gen to anon, authenticated;
grant all on all tables in schema gen to service_role;
alter default privileges in schema gen grant select on tables to anon, authenticated;
alter default privileges in schema gen grant all on tables to service_role;

alter table gen.runs enable row level security;
alter table gen.samples enable row level security;
alter table gen.provenance_manifests enable row level security;

create policy runs_read on gen.runs for select using (true);
create policy samples_read on gen.samples for select using (true);
create policy manifests_read on gen.provenance_manifests for select using (true);

-- PostgREST must be told the schema exists (db_schema list) via the dashboard
-- or management API: add `gen` alongside public, seq, nlp.
