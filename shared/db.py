"""Thin PostgREST client for the `gen` schema (service-role, server-side only).

The Streamlit tier never imports this module: it reads with the anon key
directly. Every write in the product funnels through here, behind FastAPI.
"""

from __future__ import annotations

import requests

from shared import config


class SupabaseUnavailable(Exception):
    """Raised when Supabase cannot be reached or rejects the request."""


def _headers(write: bool = False) -> dict:
    h = {
        "apikey": config.SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {config.SUPABASE_SERVICE_ROLE_KEY}",
        "Accept-Profile": config.SUPABASE_SCHEMA,
    }
    if write:
        h["Content-Profile"] = config.SUPABASE_SCHEMA
        h["Prefer"] = "return=representation"
    return h


def _check_config() -> None:
    if not (config.SUPABASE_URL and config.SUPABASE_SERVICE_ROLE_KEY):
        raise SupabaseUnavailable("SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set")


def insert(table: str, row: dict) -> dict:
    _check_config()
    try:
        resp = requests.post(
            f"{config.SUPABASE_URL}/rest/v1/{table}",
            json=row, headers=_headers(write=True), timeout=15)
    except requests.RequestException as exc:
        raise SupabaseUnavailable(f"insert into {table} failed: {type(exc).__name__}")
    if resp.status_code not in (200, 201):
        raise SupabaseUnavailable(f"insert into {table}: HTTP {resp.status_code} {resp.text[:200]}")
    return resp.json()[0]


def select(table: str, params: dict) -> list:
    _check_config()
    try:
        resp = requests.get(
            f"{config.SUPABASE_URL}/rest/v1/{table}",
            params=params, headers=_headers(), timeout=15)
    except requests.RequestException as exc:
        raise SupabaseUnavailable(f"select from {table} failed: {type(exc).__name__}")
    if resp.status_code != 200:
        raise SupabaseUnavailable(f"select from {table}: HTTP {resp.status_code} {resp.text[:200]}")
    return resp.json()


def update(table: str, match: dict, patch: dict) -> None:
    _check_config()
    params = {k: f"eq.{v}" for k, v in match.items()}
    try:
        resp = requests.patch(
            f"{config.SUPABASE_URL}/rest/v1/{table}",
            params=params, json=patch, headers=_headers(write=True), timeout=15)
    except requests.RequestException as exc:
        raise SupabaseUnavailable(f"update {table} failed: {type(exc).__name__}")
    if resp.status_code not in (200, 204):
        raise SupabaseUnavailable(f"update {table}: HTTP {resp.status_code} {resp.text[:200]}")
