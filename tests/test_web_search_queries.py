"""Provider request contracts; no network or credentials required."""

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import tavily

from web_gateway import search


class QueryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        config = Path(self.tmp.name) / "policy.json"
        config.write_text(json.dumps({"daily_budget_usd": 1, "tavily_credit_usd": 0.008, "brave_search_usd": 0.005}))
        for mock in (patch("web_gateway.budget.STORE_PATH", Path(self.tmp.name) / "usage.sqlite3"),
                     patch("web_gateway.budget.CONFIG_PATH", config)):
            mock.start()
            self.addCleanup(mock.stop)

    async def test_shared_schema_and_handler_forward_filters(self):
        import jsonschema
        import runtime_tools.registry as registry

        schema = next(t["input_schema"] for t in registry.TOOLS if t["name"] == "web_search")
        jsonschema.Draft7Validator.check_schema(schema)
        request = {
            "query": "Python 3.12 asyncio.timeout cancellation",
            "include_domains": ["docs.python.org"],
            "exclude_domains": ["old.python.org"], "use_cache": False,
        }
        jsonschema.validate(request, schema)
        with patch.object(registry, "execute_web_search", new_callable=AsyncMock, return_value="ok") as handler:
            self.assertEqual(await registry._exec_web_search(**request), "ok")
            for field, value in request.items():
                self.assertEqual(handler.call_args.kwargs[field], value)

    def test_domain_validation(self):
        self.assertEqual(search._normalize_domains([" Docs.Python.org. "]), ("docs.python.org",))
        for invalid in (["*.org"], ["a.com/path"], ["a.com OR site:b.com"], ["a.com:443"],
                        ["bad..com"], [123], "example.com", ["a.com"] * 11):
            with self.assertRaises(ValueError):
                search._normalize_domains(invalid)

    def test_brave_query_preserves_constraints(self):
        query = search._brave_query('"Python 3.12" timeout', ("docs.python.org", "python.org"), ("old.python.org",))
        self.assertEqual(query, '"Python 3.12" timeout (site:docs.python.org OR site:python.org) NOT site:old.python.org')
        for long_query in ("x" * 401, "word " * 51):
            with self.assertRaises(search.SearchRequestUnsupported):
                search._brave_query(long_query, (), ())
        with self.assertRaises(search.SearchRequestUnsupported):
            search._brave_query("x" * 390, ("example.com",), ())

    async def test_tavily_receives_native_domain_parameters(self):
        client = AsyncMock()
        client.search.return_value = {"results": []}
        with patch.object(tavily, "AsyncTavilyClient", return_value=client), patch.object(search, "credential", return_value="test"):
            await search._search_tavily(
                "Python 3.12 timeout", max_results=5, search_depth="basic", topic="general",
                time_range=None, include_domains=("docs.python.org",), exclude_domains=("old.python.org",),
            )
        args, kwargs = client.search.call_args
        self.assertEqual(args, ("Python 3.12 timeout",))
        self.assertEqual(kwargs["include_domains"], ["docs.python.org"])
        self.assertEqual(kwargs["exclude_domains"], ["old.python.org"])
        self.assertFalse(kwargs["auto_parameters"])

    async def test_brave_web_and_news_receive_operators(self):
        for topic, url in (("general", search._BRAVE_WEB_URL), ("news", search._BRAVE_NEWS_URL)):
            client = AsyncMock()
            client.get.return_value = httpx.Response(200, json={}, request=httpx.Request("GET", url))
            with patch.object(search.httpx, "AsyncClient") as factory, patch.object(search, "credential", return_value="test"):
                factory.return_value.__aenter__.return_value = client
                await search._search_brave(
                    "elections", max_results=5, search_depth="basic", topic=topic,
                    time_range="week", include_domains=("reuters.com",), exclude_domains=("old.reuters.com",),
                )
            self.assertEqual(client.get.call_args.args, (url,))
            self.assertEqual(client.get.call_args.kwargs["params"]["q"], "elections (site:reuters.com) NOT site:old.reuters.com")

    async def test_unsupported_input_does_not_disable_provider(self):
        with patch.dict(search._PROVIDER_UNAVAILABLE_UNTIL, {}, clear=True), patch.dict(
            search._PROVIDER_SEARCH,
            brave=AsyncMock(side_effect=search.SearchRequestUnsupported("brave", "too long")),
            tavily=AsyncMock(return_value=[]),
        ):
            result = await search._execute_provider_chain(
                "q", providers=("brave", "tavily"), max_results=5,
                search_depth="basic", topic="general", time_range=None,
            )
            self.assertTrue(result.startswith("No results for: q\n"))
            self.assertIn("not evidence", result)
            self.assertFalse(search._PROVIDER_UNAVAILABLE_UNTIL)


if __name__ == "__main__":
    unittest.main()

    async def test_open_circuit_provider_is_retried_when_the_other_fails(self):
        tavily = AsyncMock(side_effect=[search.SearchProviderError("tavily", "limit", status_code=432),
                                        [{"title": "T", "url": "https://example.com", "content": "back"}]])
        brave = AsyncMock(side_effect=[[{"title": "B", "url": "https://example.org", "description": "first"}],
                                       search.SearchProviderError("brave", "down", status_code=500)])
        kwargs = dict(providers=("tavily", "brave"), max_results=5, search_depth="basic",
                      topic="general", time_range=None)
        with patch.dict(search._PROVIDER_UNAVAILABLE_UNTIL, {}, clear=True), patch.dict(
                search._PROVIDER_SEARCH, tavily=tavily, brave=brave):
            first = await search._execute_provider_chain("q", **kwargs)
            self.assertIn("web_search:brave:", first)
            self.assertEqual((tavily.await_count, brave.await_count), (1, 1))
            # Tavily's circuit is open: Brave goes first, fails, Tavily is tried again.
            second = await search._execute_provider_chain("q", **kwargs)
            self.assertIn("web_search:tavily:", second)
            self.assertEqual((tavily.await_count, brave.await_count), (2, 2))
            self.assertNotIn("tavily", search._PROVIDER_UNAVAILABLE_UNTIL)
            self.assertIn("brave", search._PROVIDER_UNAVAILABLE_UNTIL)

    async def test_all_providers_failing_reports_each_once(self):
        tavily = AsyncMock(side_effect=search.SearchProviderError("tavily", "limit", status_code=432))
        brave = AsyncMock(side_effect=search.SearchProviderError("brave", "down", status_code=500))
        with patch.dict(search._PROVIDER_UNAVAILABLE_UNTIL, {}, clear=True), patch.dict(
                search._PROVIDER_SEARCH, tavily=tavily, brave=brave):
            for _ in range(2):
                result = await search._execute_provider_chain(
                    "q", providers=("tavily", "brave"), max_results=5, search_depth="basic",
                    topic="general", time_range=None)
                self.assertIn("tavily HTTP 432", result)
                self.assertIn("brave HTTP 500", result)
            self.assertEqual((tavily.await_count, brave.await_count), (2, 2))

    async def test_probe_reports_provider_outcome_without_fallback(self):
        brave = AsyncMock(side_effect=search.SearchProviderError("brave", "HTTPStatusError", status_code=401))
        tavily = AsyncMock(return_value=[{"title": "T"}])
        with patch.dict(search._PROVIDER_SEARCH, tavily=tavily, brave=brave):
            self.assertEqual(await search.probe_provider("brave"),
                             {"provider": "brave", "ok": False, "error": "HTTPStatusError", "status_code": 401})
            tavily.assert_not_awaited()
            self.assertEqual(await search.probe_provider("tavily"), {"provider": "tavily", "ok": True, "results": 1})
