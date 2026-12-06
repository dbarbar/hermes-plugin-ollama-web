"""Unit tests for the web-ollama plugin provider.

Mirrors the bundled-plugin test convention (stdlib unittest, the plugin
module spec-loaded by path; e.g. hermes-achievements' tests). Everything
environmental is stubbed so the suite is hermetic and identical on a dev
box and in CI: httpx, the host provider API (agent.web_search_provider),
and the SSRF guard module (tools.url_safety).

Run: python -m unittest discover -s tests -v
"""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- minimal fake httpx (the provider imports it at module level) ---------

class _FakeHTTPError(Exception):
    pass


class _FakeHTTPStatusError(_FakeHTTPError):
    pass


class FakeResponse:
    def __init__(self, status_code=200, text="", headers=None, json_data=None,
                 json_raises=False):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self._json_data = json_data
        self._json_raises = json_raises

    def raise_for_status(self):
        if self.status_code >= 400:
            raise _FakeHTTPStatusError(f"Client error '{self.status_code}'")

    def json(self):
        if self._json_raises:
            raise ValueError("No JSON could be decoded")
        return self._json_data


class FakeClient:
    """Stands in for the SSRF-guarded client. Configure per test."""

    response = None
    error = None
    calls = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, **kwargs):
        self.calls = {"url": url, **kwargs}
        if self.error is not None:
            raise self.error
        return self.response


def _install_stubs():
    httpx = types.ModuleType("httpx")
    httpx.HTTPError = _FakeHTTPError
    httpx.HTTPStatusError = _FakeHTTPStatusError
    httpx.post = None  # each search test swaps in its own mock
    httpx.get = None
    sys.modules["httpx"] = httpx

    wsp = types.ModuleType("agent.web_search_provider")
    wsp.WebSearchProvider = type("WebSearchProvider", (), {})
    wsp.get_provider_env = lambda name: os.environ.get(name, "")
    agent = sys.modules.get("agent") or types.ModuleType("agent")
    agent.web_search_provider = wsp
    sys.modules["agent"] = agent
    sys.modules["agent.web_search_provider"] = wsp
    return httpx


_HTTPX = _install_stubs()

_spec = importlib.util.spec_from_file_location(
    "web_ollama_provider", REPO_ROOT / "provider.py")
provider = importlib.util.module_from_spec(_spec)
sys.modules["web_ollama_provider"] = provider
_spec.loader.exec_module(provider)


def _url_safety_stub(response=None, error=None):
    """Install a tools.url_safety stub; the provider lazy-imports it inside
    _local_fallback(), so binding it in sys.modules controls the behavior."""
    mod = types.ModuleType("tools.url_safety")

    def create_ssrf_safe_client(**kwargs):
        client = FakeClient()
        client.response = response
        client.error = error
        mod.last_client = client
        return client

    mod.create_ssrf_safe_client = create_ssrf_safe_client
    sys.modules["tools.url_safety"] = mod
    return mod


_HTML_PAGE = (
    "<!DOCTYPE html><html><head><title>Hi &amp; Bye</title>"
    "<style>.x{color:red}</style>"
    "<script>var tracked=1;</script></head>"
    "<body><p>Hello &nbsp;<b>world</b></p></body></html>"
)


class ProviderBase(unittest.TestCase):
    def setUp(self):
        self.prov = provider.OllamaWebSearchProvider()
        self.module = provider
        self._httpx_patcher = patch.dict(sys.modules)
        self._httpx_patcher.start()

    def tearDown(self):
        self._httpx_patcher.stop()

    def _post(self, response=None, side_effect=None):
        """Swap the stub httpx.post for the test's canned outcome."""
        mock = MagicMock(return_value=response, side_effect=side_effect)
        _HTTPX.post = mock
        return mock


class ProviderBasics(ProviderBase):
    def test_is_available_follows_key_presence(self):
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            self.assertTrue(self.prov.is_available())
        with patch.dict(os.environ, {"OLLAMA_API_KEY": ""}):
            self.assertFalse(self.prov.is_available())

    def test_provider_name(self):
        self.assertEqual(self.prov.name, "ollama")
        self.assertTrue(self.prov.supports_search())
        self.assertTrue(self.prov.supports_extract())


class SearchTests(ProviderBase):
    def test_success_builds_legacy_envelope(self):
        mock = self._post(FakeResponse(200, json_data={"results": [
            {"title": "T1", "url": "https://u1", "content": "c" * 1000},
            {"url": "https://u2"},   # sparse entry: defaults must hold
        ]}))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            res = self.prov.search("hello")
        self.assertTrue(res["success"])
        web = res["data"]["web"]
        self.assertEqual([w["position"] for w in web], [1, 2])
        self.assertEqual(web[0]["title"], "T1")
        self.assertEqual(len(web[0]["description"]), 600)  # snippet cap
        self.assertEqual(web[1]["title"], "")
        self.assertEqual(web[1]["description"], "")
        self.assertEqual(mock.call_args.kwargs["json"],
                         {"query": "hello", "max_results": 5})

    def test_limit_clamped_to_documented_max(self):
        mock = self._post(FakeResponse(200, json_data={"results": []}))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            self.prov.search("q", limit=50)
        self.assertEqual(mock.call_args.kwargs["json"]["max_results"], 10)

    def test_http_error_reported_not_raised(self):
        self._post(side_effect=_FakeHTTPError("connection refused"))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            res = self.prov.search("q")
        self.assertFalse(res["success"])
        self.assertIn("Ollama web search failed", res["error"])

    def test_non_json_reported_not_raised(self):
        self._post(FakeResponse(200, json_data=None, json_raises=True))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            res = self.prov.search("q")
        self.assertFalse(res["success"])
        self.assertIn("unexpected JSON", res["error"])

    def test_without_key_no_call_is_made(self):
        mock = self._post(FakeResponse(200, json_data={"results": []}))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": ""}):
            res = self.prov.search("q")
        self.assertFalse(res["success"])
        self.assertIn("OLLAMA_API_KEY is not set", res["error"])
        mock.assert_not_called()


class ExtractTests(ProviderBase):
    def test_ok_page_carries_title_content_links(self):
        mock = self._post(response=FakeResponse(
            200, json_data={"title": "Page", "content": "body text",
                            "links": ["/next", "https://out"]}))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            pages = self.prov.extract(["https://one"])
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["title"], "Page")
        self.assertEqual(pages[0]["content"], "body text")
        self.assertEqual(pages[0]["metadata"]["links"], ["/next", "https://out"])
        self.assertEqual(mock.call_args.kwargs["json"], {"url": "https://one"})

    def test_failure_is_per_url_and_never_breaks_the_batch(self):
        self._post(side_effect=[
            _FakeHTTPStatusError("Client error '404'"),
            FakeResponse(200, json_data={"title": "Two", "content": "b2"}),
        ])
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            pages = self.prov.extract(["https://bad", "https://good"])
        self.assertIn("Ollama web fetch failed", pages[0]["error"])
        self.assertIn("404", pages[0]["error"])
        self.assertEqual(pages[1]["content"], "b2")
        self.assertEqual(pages[1].get("error"), None)

    def test_without_key_reports_per_url(self):
        self._post(FakeResponse(200, json_data={"results": []}))
        with patch.dict(os.environ, {"OLLAMA_API_KEY": ""}):
            pages = self.prov.extract(["https://one"])
        self.assertIn("OLLAMA_API_KEY is not set", pages[0]["error"])


class LocalFallbackTests(ProviderBase):
    """The fallback path: Ollama 404s, then tools.url_safety fetches."""

    def _ollama_404(self):
        return self._post(side_effect=_FakeHTTPStatusError(
            "Client error '404 Not Found' for url 'https://ollama.com/api/web_fetch'"))

    def test_rescues_page_through_the_guarded_client(self):
        stub = _url_safety_stub(response=FakeResponse(
            200, text=_HTML_PAGE, headers={"content-type": "text/html"}))
        self._ollama_404()
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            pages = self.prov.extract(["https://cdn-example.host/"])
        self.assertEqual(pages[0].get("error"), None)
        self.assertEqual(pages[0]["metadata"]["source"], "local-fallback")
        self.assertEqual(pages[0]["title"], "Hi & Bye")
        text = pages[0]["content"]
        self.assertIn("Hello", text)
        self.assertIn("world", text)
        self.assertNotIn("tracked", text)   # <script> stripped
        self.assertNotIn("color:red", text)  # <style> stripped
        self.assertLessEqual(len(text), len(_HTML_PAGE))
        # the client contract: fetched with the guard's timeout settings
        self.assertEqual(stub.last_client.calls["url"], "https://cdn-example.host/")
        self.assertIs(stub.last_client.calls["follow_redirects"], True)

    def test_non_html_body_passthrough(self):
        raw = '{\"k\":1}' * 200
        _url_safety_stub(response=FakeResponse(
            200, text=raw, headers={"content-type": "application/json"}))
        self._ollama_404()
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            pages = self.prov.extract(["https://cdn-example.host/data.json"])
        self.assertEqual(pages[0]["content"], raw)

    def test_guard_block_becomes_error_entry(self):
        _url_safety_stub(error=_FakeHTTPStatusError(
            "Blocked request to private/internal address during connect"))
        self._ollama_404()
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}):
            pages = self.prov.extract(["http://127.0.0.1/"])
        self.assertIsNone(pages[0].get("content"))
        self.assertIn("Ollama web fetch failed", pages[0].get("error", ""))

    def test_refuses_when_guard_machinery_absent(self):
        self._ollama_404()
        with patch.dict(os.environ, {"OLLAMA_API_KEY": "k"}), \
             patch.dict(sys.modules, {"tools.url_safety": None}):
            pages = self.prov.extract(["https://cdn-example.host/"])
        self.assertIsNone(pages[0].get("content"))
        self.assertIn("Ollama web fetch failed", pages[0].get("error", ""))


class AlwaysBlockedFloorContract(ProviderBase):
    """Documents the contract the fallback leans on: the wrapper (and the
    guarded client) refuse internal targets, so only public URLs reach the
    provider. The guard module itself ships in Hermes core."""

    def test_url_safety_module_is_not_part_of_this_plugin(self):
        self.assertIsNone(provider.__dict__.get("is_safe_url"))


if __name__ == "__main__":
    unittest.main()
