"""Ollama Cloud web search + fetch provider — user plugin.

Config: ``web.search_backend`` / ``web.extract_backend`` / ``web.backend: ollama``.
Env: OLLAMA_API_KEY (required); OLLAMA_WEB_SEARCH_URL overrides the API base
(default https://ollama.com/api).

API (https://docs.ollama.com/capabilities/web-search):
    POST /api/web_search  {"query", "max_results" (default 5, max 10, silently clamped above)} -> {"results": [{"title", "url", "content"}]}
    POST /api/web_fetch   {"url"}                  -> {"title", "content", "links"}
"""
from __future__ import annotations

import html
import logging
import re
from typing import Any, Dict, List, Optional

import httpx

from agent.web_search_provider import WebSearchProvider, get_provider_env

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "https://ollama.com/api"
_SNIPPET_MAX_CHARS = 600  # search results are metadata; full page content comes from extract()
_FALLBACK_MAX_TEXT = 200_000  # local fallback: non-HTML bodies capped here; tool wrapper truncates anyway
_TIMEOUT_SEARCH = 30.0
_TIMEOUT_FETCH = 60.0


class OllamaWebSearchProvider(WebSearchProvider):
    """Search + extract against Ollama's hosted APIs (Bearer-key auth)."""

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def display_name(self) -> str:
        return "Ollama Cloud"

    def _key(self) -> str:
        return get_provider_env("OLLAMA_API_KEY")

    def _api_base(self) -> str:
        return (get_provider_env("OLLAMA_WEB_SEARCH_URL") or _DEFAULT_API_BASE).rstrip("/")

    def is_available(self) -> bool:
        # Cheap, non-network check only (runs at registration and every `hermes tools` paint).
        return bool(self._key())

    # Ollama has both APIs, so this provider services both tools.
    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return True

    def _post(self, path: str, payload: Dict[str, Any], timeout: float) -> httpx.Response:
        return httpx.post(
            f"{self._api_base()}{path}",
            json=payload,
            headers={"Authorization": f"Bearer {self._key()}"},
            timeout=timeout,
        )

    def _local_fallback(self, target: str) -> Optional[Dict[str, Any]]:
        """Direct local fetch when Ollama's web_fetch refuses a host.

        Ollama's fetcher 404s with {"error": "not found"} for some host
        categories it will not fetch (observed 2026-12-06: several CDN and
        asset-delivery domains), while those URLs return 200 to a plain
        HTTP client and apex-hosted pages fetch fine.

        The fetch runs through Hermes' SSRF-guarded httpx client when the
        host's tools.url_safety machinery is importable: every DNS answer
        is re-validated at TCP-connect time and the connection dials the
        validated IP (private/loopback/link-local/CGNAT/reserved classes
        and the cloud-metadata endpoints stay unreachable; redirects
        re-validate per hop; Unix sockets refused). If the guard cannot
        be imported, the fallback refuses to run rather than fetching
        unguarded.
        """
        try:
            from tools.url_safety import create_ssrf_safe_client
        except ImportError:
            logger.info("SSRF guard unavailable; local fallback refused for %s", target)
            return None
        try:
            with create_ssrf_safe_client(timeout=_TIMEOUT_FETCH) as client:
                resp = client.get(target, follow_redirects=True)
        except Exception as exc:
            logger.info("Local fallback blocked or failed for %s: %s", target, exc)
            return None
        if resp.status_code != 200:
            return None
        raw = resp.text
        title_m = re.search(r"(?is)<title[^>]*>([^<]*)", raw)
        title = html.unescape(title_m.group(1)).strip() if title_m else ""
        ctype = resp.headers.get("content-type", "")
        if "html" in ctype.lower():
            text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
            text = re.sub(r"(?is)<[^>]+>", " ", text)
            text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        else:
            text = raw[: _FALLBACK_MAX_TEXT]
        return {
            "url": target,
            "title": title[:200],
            "content": text,
            "raw_content": text,
            "metadata": {"source": "local-fallback"},
        }

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """Legacy envelope: {"success": True, "data": {"web": [{"title","url","description","position"}]}}."""
        key = self._key()
        if not key:
            return {"success": False, "error": "OLLAMA_API_KEY is not set"}
        try:
            count = max(1, min(int(limit), 10))  # documented max_results cap (docs.ollama.com/capabilities/web-search)
            resp = self._post("/web_search", {"query": query, "max_results": count}, _TIMEOUT_SEARCH)
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if not isinstance(results, list):
                results = []
        except httpx.HTTPError as exc:
            logger.warning("Ollama web search failed: %s", exc)
            return {"success": False, "error": f"Ollama web search failed: {exc}"}
        except ValueError as exc:
            logger.warning("Ollama web search returned non-JSON: %s", exc)
            return {"success": False, "error": f"Ollama web search returned unexpected JSON: {exc}"}
        web = [
            {
                "title": str(r.get("title") or ""),
                "url": str(r.get("url") or ""),
                "description": str(r.get("content") or "")[:_SNIPPET_MAX_CHARS],
                "position": idx + 1,
            }
            for idx, r in enumerate(results)
            if isinstance(r, dict)
        ]
        logger.info("Ollama search: %d result(s) for '%s'", len(web), query)
        return {"success": True, "data": {"web": web}}

    def extract(self, urls: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        """Per-URL fetch; failures become items with an ``error`` field (never fail the batch).

        Ollama's API is one-page-per-call, so a multi-URL extract is a sequence of calls.
        The tool wrapper already handles SSRF checks, truncation (``char_limit``), and
        base64 conversion — unknown ``kwargs`` (format, include_raw, ...) are ignored.
        """
        key = self._key()
        pages: List[Dict[str, Any]] = []
        for url in urls:
            target = str(url)
            if not key:
                pages.append({"url": target, "title": "", "error": "OLLAMA_API_KEY is not set"})
                continue
            try:
                resp = self._post("/web_fetch", {"url": target}, _TIMEOUT_FETCH)
                resp.raise_for_status()
                data = resp.json()
                content = str(data.get("content") or "")
                links = data.get("links") if isinstance(data.get("links"), list) else []
                pages.append({
                    "url": target,
                    "title": str(data.get("title") or ""),
                    "content": content,
                    "raw_content": content,
                    "metadata": {"links": links},
                })
                logger.info("Ollama fetch: %s ok (%d chars)", target, len(content))
            except httpx.HTTPStatusError as exc:
                # Ollama's fetcher refuses some host categories (404
                # {"error":"not found"} for certain CDN and asset-delivery
                # domains, while the same URLs fetch fine directly).
                # Retry with a direct local fetch before giving up.
                local = self._local_fallback(target)
                if local is not None:
                    logger.info("Ollama fetch %s refused; local fallback used", target)
                    pages.append(local)
                else:
                    logger.info("Ollama fetch failed for %s: %s", target, exc)
                    pages.append({"url": target, "title": "", "raw_content": "",
                                  "error": f"Ollama web fetch failed: {exc}"})
            except httpx.HTTPError as exc:
                logger.info("Ollama fetch failed for %s: %s", target, exc)
                pages.append({"url": target, "title": "", "raw_content": "",
                              "error": f"Ollama web fetch failed: {exc}"})
            except ValueError as exc:
                logger.info("Ollama fetch returned non-JSON for %s: %s", target, exc)
                pages.append({"url": target, "title": "", "error":
                              f"Ollama web fetch returned unexpected JSON: {exc}"})
        return pages

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "subscription",
            "tag": "paid subscription",
            "env_vars": [{
                "key": "OLLAMA_API_KEY",
                "prompt": "Ollama API key (https://ollama.com/settings/keys)",
                "url": "https://ollama.com/settings/keys",
            }],
        }