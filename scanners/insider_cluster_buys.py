"""Screen for recent open-market Form 4 buying by several insiders."""

import os

import pandas as pd
import requests
from sqlalchemy.orm import Session

from core.model import Company, Exchange
from scanners.scanner_sdk import BaseScanner

URL = "https://api.alphai.io/api/news/insider/clusters/"
MAX_PAGES = 15


class InsiderClusterBuysScanner(BaseScanner):
    """
    US stocks with purchases by at least two independent insiders, including
    an officer or director. Each row represents one buying episode. Days are
    counted from the latest SEC filing in that episode, so check the purchase
    dates separately. This is a current research screen, unsuitable for replay.

    Requires your own ALPHAI_API_KEY. Fetches the market list once per scan
    (up to 15 pages of 20 episodes), then matches your candidates locally.
    """

    @staticmethod
    def define_parameters():
        return [
            {"name": "days", "type": "select", "options": [7, 1, 3, 14, 30],
             "default": 7, "label": "Latest filing within (days)"},
            {"name": "min_buyers", "type": "select", "options": list(range(2, 11)),
             "default": 2, "label": "Min. independent buyers"},
        ]

    def _episodes(self, key):
        params = {
            "days": self.params.get("days", 7),
            "min_buyers": self.params.get("min_buyers", 2),
            "pattern": "open_market",
            "sort": "buyers",
            "page_size": 20,
        }
        headers = {"Authorization": f"Bearer {key}"}
        seen = set()
        for _ in range(MAX_PAGES):
            response = requests.get(URL, params=params, headers=headers,
                                    timeout=10, allow_redirects=False)
            if response.status_code == 401:
                raise RuntimeError("Check your ALPHAI_API_KEY.")
            if response.status_code == 429:
                raise RuntimeError("AlphAI rate limit reached. Try again later.")
            if response.status_code != 200:
                raise RuntimeError(f"AlphAI returned HTTP {response.status_code}.")
            page = response.json()
            yield from page["results"]
            cursor = page["next_cursor"]
            if cursor is None:
                return
            if not cursor or cursor in seen:
                raise RuntimeError("Invalid cursor in AlphAI response. Scan incomplete.")
            seen.add(cursor)
            params = {**params, "cursor": cursor}
        raise RuntimeError("Too many results for one scan. Narrow the filing window or raise min_buyers.")

    def run_scan(self, db: Session, candidate_query=None) -> pd.DataFrame:
        if self.params.get("market", "us") != "us":
            raise ValueError("Select the US market for this SEC Form 4 scanner.")
        key = os.getenv("ALPHAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set ALPHAI_API_KEY to your own AlphAI API key.")

        # A supplied query may already have a limit. Preserve its exact selection.
        if candidate_query is not None:
            candidates = candidate_query.all()
            if not candidates:
                return pd.DataFrame()
        episodes = list(self._episodes(key))
        if not episodes:
            return pd.DataFrame()
        if candidate_query is None:
            symbols = {episode["ticker"].replace(".", "-") for episode in episodes}
            candidates = db.query(Company).filter(
                Company.isactive.is_(True),
                Company.exchange.in_(db.query(Exchange.exchange_code).filter(Exchange.country_code == "us")),
                Company.symbol.in_(symbols),
            ).all()

        companies = {c.symbol.upper().replace(".", "-"): c for c in candidates}
        rows = []
        for episode in episodes:
            company = companies.get(episode["ticker"].replace(".", "-"))
            if company is None:
                continue
            rows.append({
                "symbol": company.symbol,
                "longname": company.longname,
                "buyers": episode["buyers"],
                "known_at": episode["known_at"],
                "first_buy": episode["window_start"],
                "last_buy": episode["window_end"],
                "filings": episode["filings"],
                "sec_links": [f["sec_url"] for f in episode["filings_detail"]],
            })
        return pd.DataFrame(rows)
