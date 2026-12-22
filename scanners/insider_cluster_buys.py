"""Screen for recent open-market Form 4 buying by several insiders."""

import os

import pandas as pd
import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from core.model import Company, Exchange
from scanners.scanner_sdk import BaseScanner

URL = "https://api.alphai.io/api/news/insider/clusters/"
MAX_PAGES = 15
COLUMNS = ("symbol", "longname", "buyers", "known_at", "first_buy", "last_buy", "filings", "sec_links")


class InsiderClusterBuysScanner(BaseScanner):
    """
    US stocks with purchases by at least two independent insiders, including
    an officer or director. Each row represents one buying episode. Days are
    counted from the latest SEC filing in that episode, so check the purchase
    dates separately. This is a current research screen, unsuitable for replay.

    Requires your own ALPHAI_API_KEY. Fetches the market list once per scan
    (up to 15 pages of 20 episodes), then matches your candidates locally.
    
    Anyone who can run the scanner on that server can use its quota. Each scan 
    requests up to 15 pages, matches the companies locally and stops with an 
    error if it can't finish. Narrow the window or raise the minimum buyer 
    count if you hit the page cap.

    The default seven-day window applies to the latest filing. Check the first 
    and last purchase dates in the row, since both can be earlier. 
    """

    @staticmethod
    def define_parameters():
        return [
            {"name": "days", "type": "select", "options": [7, 1, 3, 14, 30],
             "default": 7, "label": "Latest filing within (days)"},
            {"name": "min_buyers", "type": "select", "options": list(range(2, 11)),
             "default": 2, "label": "Min. independent buyers"},
        ]

    @staticmethod
    def get_sort_info():
        return {"by": "buyers", "ascending": False}

    @staticmethod
    def get_leading_columns():
        return list(COLUMNS[:4])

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
        as_of = None
        for _ in range(MAX_PAGES):
            try:
                response = requests.get(URL, params=params, headers=headers,
                                        timeout=10, allow_redirects=False)
            except requests.RequestException:
                # The Market Scanner page displays the full traceback.
                raise RuntimeError("Could not reach AlphAI. Scan incomplete.") from None
            if response.status_code == 401:
                raise RuntimeError("Check your ALPHAI_API_KEY.")
            if response.status_code == 403:
                raise RuntimeError("Check your AlphAI access and filing window.")
            if response.status_code == 429:
                raise RuntimeError("AlphAI rate limit reached. Try again later.")
            if response.status_code != 200:
                raise RuntimeError(f"AlphAI returned HTTP {response.status_code}.")
            try:
                page = response.json()
                stamp, results, cursor = page["meta"]["as_of"], page["results"], page["next_cursor"]
                if not isinstance(stamp, str) or not stamp or not isinstance(results, list):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                raise RuntimeError("Invalid AlphAI page. Scan incomplete.") from None
            if as_of is not None and stamp != as_of:
                raise RuntimeError("AlphAI refreshed during this scan. Try again in a minute.")
            as_of = stamp
            yield from results
            if cursor is None:
                return
            if not isinstance(cursor, str) or not cursor or cursor in seen or not results:
                raise RuntimeError("Invalid cursor in AlphAI response. Scan incomplete.")
            seen.add(cursor)
            params = {**params, "cursor": cursor}
        raise RuntimeError("Too many results for one scan. Narrow the filing window or raise min_buyers.")

    def run_scan(self, db: Session, candidate_query=None) -> pd.DataFrame:
        if self.params.get("market", "us") != "us":
            raise ValueError("Select the US market for this SEC Form 4 scanner.")

        # Apply the US filter outside the caller's query to preserve any limit.
        candidates = db.query(Company.symbol, Company.longname).filter(
            Company.isactive.is_(True),
            Company.symbol != "",
            Company.exchange.in_(select(Exchange.exchange_code).where(Exchange.country_code == "us")),
        )
        if candidate_query is not None:
            candidates = candidates.filter(Company.symbol.in_(select(candidate_query.subquery().c.symbol)))
        if candidates.first() is None:
            return pd.DataFrame(columns=COLUMNS)

        key = os.getenv("ALPHAI_API_KEY", "").strip()
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise RuntimeError("Set ALPHAI_API_KEY to your own AlphAI API key.")

        # Match both the filing spelling BRK.B and Yahoo's BRK-B, preferring an exact match.
        episodes = list(self._episodes(key))
        if not episodes:
            return pd.DataFrame(columns=COLUMNS)
        tickers = {episode["ticker"] for episode in episodes}
        aliases = {t: t.replace(".", "-") if "." in t else t.replace("-", ".") for t in tickers}
        symbols = tickers.union(aliases.values())
        companies = {c.symbol: c for c in candidates.filter(Company.symbol.in_(symbols))}
        rows = []
        for episode in episodes:
            ticker = episode["ticker"]
            company = companies.get(ticker) or companies.get(aliases[ticker])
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
        return pd.DataFrame(rows, columns=COLUMNS)
