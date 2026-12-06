# hermes-plugin-ollama-web

An [Hermes Agent](https://github.com/NousResearch/hermes-agent) web backend plugin:
backs the built-in `web_search` / `web_extract` tools with the
[Ollama Cloud](https://ollama.com) web APIs (`POST /api/web_search`,
`POST /api/web_fetch`, bearer-key auth).

## Why the fallback

Ollama's `web_fetch` returns `404 {"error": "not found"}` for some host
categories it will not fetch (observed 2026-12-06: several CDN and
asset-delivery domains), while those URLs return 200 to a plain HTTP client
and apex-hosted pages fetch fine. This plugin keeps Ollama as the primary fetch
path and, when it refuses a URL, retries once with a direct local fetch from
the Hermes host and returns the page title and text instead of an error.
Search is unaffected (endpoint healthy).

Only fetches the exact URL the Hermes tool wrapper already resolved and
SSRF-checked; no new reach.

## Install

```bash
hermes plugins install github.com/dbarbar/hermes-plugin-ollama-web \
  --ref <commit-sha> --enable --yes-deps
```

Requires `OLLAMA_API_KEY` in the profile's `.env`
(https://ollama.com/settings/keys). Per-profile installs are pinned to the
commit SHA; `hermes plugins pack export` from an installed profile produces a
`hermes-pack.yaml` you can reuse to install the same pinned set elsewhere.

## Testing note

Public repo, so GitHub Actions runs are free and do not draw from the
Free plan's 2,000 private-repo minutes/month.

## Tests

```bash
python -m unittest discover -s tests -v
```

Stdlib unittest only (no test dependencies). The suite is hermetic: httpx,
the Hermes provider API, and the SSRF-guard module are stubbed at the seams
in `tests/test_provider.py`, so it behaves identically on a dev box and in
CI. CI runs the suite on every push and PR (`.github/workflows/test.yml`).
