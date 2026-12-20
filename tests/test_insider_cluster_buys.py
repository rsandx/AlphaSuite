"""Run offline with python -m unittest discover -s tests."""
import traceback
import unittest
from unittest.mock import Mock, patch

import requests
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from core.model import Company, Exchange
from scanners.insider_cluster_buys import InsiderClusterBuysScanner


def page(symbol=None, cursor=None, stamp="2026-12-17T19:00:00Z"):
    item = {
        "ticker": symbol, "buyers": 2, "buyers_total": 3, "filings": 3, "pattern": "open_market",
        "known_at": "2026-12-17T18:00:00Z",
        "window_start": "2026-12-07", "window_end": "2026-12-15",
        "filings_detail": [{"sec_url": f"https://example.org/{i}"} for i in range(3)],
    }
    response = Mock(status_code=200)
    response.json.return_value = {
        "results": [item] if symbol else [], "next_cursor": cursor,
        "meta": {"as_of": stamp, "research_only": True, "point_in_time": False},
    }
    return response


@patch.dict("os.environ", {"ALPHAI_API_KEY": "test-key"})
@patch("scanners.insider_cluster_buys.requests.get")
class InsiderClusterTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Company.__table__.create(engine)
        Exchange.__table__.create(engine)
        self.db = Session(engine)
        self.addCleanup(self.db.close)
        self.db.add(Exchange(continent="NA", country="USA", country_code="us", exchange_code="NMS",
                             name="Test", open_time="09:30", close_time="16:00", timezone="ET"))
        self.db.add_all([Company(symbol=s, exchange="NMS") for s in ("AAA", "BBB-A")])
        self.scan = InsiderClusterBuysScanner()

    def test_candidate_intersection_across_pages(self, get):
        get.side_effect = [page("AAA", "more"), page("BBB.A")]
        query = (self.db.query(Company).join(Exchange, Exchange.exchange_code == Company.exchange)
                 .order_by(Company.symbol.desc()).limit(1))
        result = self.scan.run_scan(self.db, query)
        self.assertEqual(result.symbol.tolist(), ["BBB-A"])
        self.assertEqual(result.buyers.tolist(), [2])
        self.assertEqual(result.sec_links[0][2], "https://example.org/2")
        params = {"days": 7, "min_buyers": 2, "pattern": "open_market", "sort": "buyers", "page_size": 20}
        for call, expected in zip(get.call_args_list, [params, {**params, "cursor": "more"}]):
            self.assertEqual(call.args, ("https://api.alphai.io/api/news/insider/clusters/",))
            self.assertEqual(call.kwargs["params"], expected)
            self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer test-key"})
            self.assertFalse(call.kwargs["allow_redirects"])

    def test_default_us_universe(self, get):
        self.db.add(Company(symbol="CCC.A", exchange="NMS"))
        get.side_effect = [page("NOTHELD", "more"), page("CCC.A", "last"), page("BBB.A")]
        self.assertEqual(self.scan.run_scan(self.db).symbol.tolist(), ["CCC.A", "BBB-A"])

    def test_share_class_spelling_prefers_an_exact_match(self, get):
        self.db.add(Company(symbol="CCC.A", exchange="NMS"))
        get.side_effect = [page("CCC-A"), page("CCC-A")]
        self.assertEqual(self.scan.run_scan(self.db).symbol.tolist(), ["CCC.A"])
        self.db.add(Company(symbol="CCC-A", exchange="NMS"))
        self.assertEqual(self.scan.run_scan(self.db).symbol.tolist(), ["CCC-A"])

    def test_ineligible_candidates_do_not_trigger_requests(self, get):
        self.db.add_all([Company(symbol="INACTIVE", exchange="NMS", isactive=False),
                         Company(symbol="FOREIGN", exchange="TOR"), Company(exchange="NMS")])
        selected = self.db.query(Company).order_by(Company.id.desc()).limit(3)
        self.assertTrue(self.scan.run_scan(self.db, selected).empty)
        self.db.query(Company).delete()
        self.assertTrue(self.scan.run_scan(self.db).empty)
        get.assert_not_called()

    def test_empty_page_and_no_local_match_keep_display_columns(self, get):
        get.side_effect = [page(), page("OUTSIDE")]
        for _ in range(2):
            result = self.scan.run_scan(self.db)
            self.assertTrue(result.empty)
            self.assertIn(self.scan.get_sort_info()["by"], result.columns)
            self.assertTrue(set(self.scan.get_leading_columns()).issubset(result.columns))

    def test_scanner_parameters_and_market(self, get):
        params = {p["name"]: p["options"][0] for p in self.scan.define_parameters()}
        self.assertEqual(params, {"days": 7, "min_buyers": 2})
        with self.assertRaisesRegex(ValueError, "US market"):
            InsiderClusterBuysScanner({"market": "ca"}).run_scan(self.db)
        get.assert_not_called()
        get.return_value = page()
        InsiderClusterBuysScanner({"days": 30, "min_buyers": 10}).run_scan(self.db)
        self.assertEqual(get.call_args.kwargs["params"]["days"], 30)
        self.assertEqual(get.call_args.kwargs["params"]["min_buyers"], 10)

    def test_quota_failure_never_returns_partial_results(self, get):
        get.side_effect = [page("AAA", "more"), Mock(status_code=429)]
        with self.assertRaisesRegex(RuntimeError, "rate limit"):
            self.scan.run_scan(self.db)

    def test_changed_snapshot_or_invalid_page_aborts_scan(self, get):
        malformed = page()
        malformed.json.return_value["results"] = {}
        for last in [page("AAA", "more"), page("AAA", 1), malformed,
                     page("BBB.A", stamp="2026-12-17T19:05:00Z")]:
            with self.subTest(page=last):
                get.side_effect = [page("AAA", "more"), last]
                with self.assertRaises(RuntimeError):
                    self.scan.run_scan(self.db)

    def test_last_page_at_limit_and_overflow(self, get):
        for cursor in (None, "another"):
            get.reset_mock()
            get.side_effect = [page(f"OUTSIDE{i}", str(i)) for i in range(14)] + [page("AAA", cursor)]
            if cursor is None:
                self.assertEqual(self.scan.run_scan(self.db).symbol.tolist(), ["AAA"])
            else:
                with self.assertRaisesRegex(RuntimeError, "Narrow"):
                    self.scan.run_scan(self.db)
            self.assertEqual(get.call_count, 15)

    def test_invalid_key_or_transport_error_is_redacted_from_traceback(self, get):
        with (
            patch.dict("os.environ", {"ALPHAI_API_KEY": "test-key\nmalformed"}),
            self.assertRaisesRegex(RuntimeError, "ALPHAI_API_KEY"),
        ):
            self.scan.run_scan(self.db)
        get.assert_not_called()
        get.side_effect = requests.RequestException("Bearer test-key")
        try:
            self.scan.run_scan(self.db)
        except RuntimeError:
            self.assertNotIn("test-key", traceback.format_exc())
        else:
            self.fail("Expected transport error")

    def test_empty_candidates_and_missing_key_cost_nothing(self, get):
        self.assertTrue(self.scan.run_scan(self.db, self.db.query(Company).limit(0)).empty)
        with patch.dict("os.environ", {"ALPHAI_API_KEY": ""}), self.assertRaisesRegex(RuntimeError, "ALPHAI_API_KEY"):
            self.scan.run_scan(self.db)
        get.assert_not_called()
