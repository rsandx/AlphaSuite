"""Run offline with python -m unittest discover -s tests."""
import unittest
from unittest.mock import Mock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from core.model import Company, Exchange
from scanners.insider_cluster_buys import InsiderClusterBuysScanner


def page(symbol, cursor=None):
    item = {
        "ticker": symbol, "buyers": 2, "buyers_total": 3, "filings": 3,
        "known_at": "2026-12-17T18:00:00Z",
        "window_start": "2026-12-07", "window_end": "2026-12-15",
        "filings_detail": [{"sec_url": f"https://example.org/{i}"} for i in range(3)],
    }
    response = Mock(status_code=200)
    response.json.return_value = {"results": [item], "next_cursor": cursor}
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
        query = self.db.query(Company).filter_by(symbol="BBB-A").limit(1)
        result = self.scan.run_scan(self.db, query)
        self.assertEqual(result.symbol.tolist(), ["BBB-A"])
        self.assertEqual(result.buyers.tolist(), [2])
        self.assertEqual(result.sec_links[0][2], "https://example.org/2")
        self.assertNotIn("cursor", get.call_args_list[0].kwargs["params"])
        self.assertEqual(get.call_args.kwargs["params"]["cursor"], "more")
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")

    def test_default_us_universe(self, get):
        get.side_effect = [page("NOTHELD", "more"), page("AAA")]
        self.assertEqual(self.scan.run_scan(self.db).symbol.tolist(), ["AAA"])

    def test_quota_failure_never_returns_partial_results(self, get):
        get.side_effect = [page("AAA", "more"), Mock(status_code=429)]
        with self.assertRaisesRegex(RuntimeError, "rate limit"):
            self.scan.run_scan(self.db)

    def test_empty_candidates_and_missing_key_cost_nothing(self, get):
        self.assertTrue(self.scan.run_scan(self.db, self.db.query(Company).limit(0)).empty)
        with patch.dict("os.environ", {"ALPHAI_API_KEY": ""}), self.assertRaisesRegex(RuntimeError, "ALPHAI_API_KEY"):
            self.scan.run_scan(self.db)
        get.assert_not_called()
