"""Scanner: stocks people are suddenly talking about, from AssetFeed daily mention counts."""
import logging
import os
import re
from datetime import date, datetime, timezone

import pandas as pd
import requests
from sqlalchemy.orm import Session

from core.model import Company, Exchange
from scanners.scanner_sdk import BaseScanner

logger = logging.getLogger(__name__)

API_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
KEY_VARIABLE = "ASSETFEED_API_KEY"


class AssetfeedMentionsSpikeScanner(BaseScanner):
    """
    Marks the stocks people are suddenly talking about.

    Goal:
        Take a short list of liquid names and keep the ones whose mentions on the last
        full day are far above their recent average. On a quiet day it returns nothing.

    Criteria:
        - The largest companies that pass the market cap and average volume filters (30 by default).
        - Mentions on the last full day (UTC) are at least `spike_ratio` times the average of the earlier days.
        - Mentions on that day are at least `min_mentions`, so 2 against 0.5 does not count.

    Needs your own AssetFeed API key in ASSETFEED_API_KEY, and the key has to return
    at least 7 days of history. One request per ticker.
    """

    @staticmethod
    def define_parameters():
        return [
            {"name": "min_market_cap", "type": "int", "default": 1000000000, "label": "Min. Market Cap"},
            {"name": "min_avg_volume", "type": "int", "default": 250000, "label": "Min. Avg. Volume"},
            {"name": "max_tickers", "type": "int", "default": 30, "label": "Max Tickers to Check"},
            {"name": "spike_ratio", "type": "float", "default": 2.0, "label": "Spike Ratio"},
            {"name": "min_mentions", "type": "int", "default": 20, "label": "Min. Mentions"},
            {"name": "history_days", "type": "select", "default": 7, "options": [7, 14, 30], "label": "History (days)"},
        ]

    def run_scan(self, db: Session, candidate_query=None) -> pd.DataFrame:
        # Mentions do not need price history, so this does not go through the price loop of BaseScanner.
        key = os.getenv(KEY_VARIABLE, "").strip()
        if not key:
            raise RuntimeError(f"Set {KEY_VARIABLE} to your AssetFeed API key.")

        if candidate_query is None:
            market = self.params.get("market", "us")
            candidate_query = (
                db.query(Company)
                .filter(
                    Company.isactive == True,  # noqa: E712
                    Company.exchange.in_(db.query(Exchange.exchange_code).filter(Exchange.country_code == market)),
                    Company.marketcap > self.params.get("min_market_cap", 1000000000),
                    Company.averagevolume >= self.params.get("min_avg_volume", 250000),
                )
                .order_by(Company.marketcap.desc())
                .limit(self.params.get("max_tickers", 30))
            )

        rows = []
        for company in candidate_query.all():
            series = self._mentions(company.symbol, self.params.get("history_days", 7), key)
            row = self._spike(series)
            if row:
                rows.append({"symbol": company.symbol, **row,
                             "longname": company.longname, "marketcap": company.marketcap})

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(by="ratio", ascending=False)
        return df

    def _spike(self, series: list) -> dict | None:
        """The latest full day against the average of the days before it, or None on a quiet day."""
        today = datetime.now(timezone.utc).date()
        days = sorted((day, value) for day, value in series if day < today and value is not None)
        if len(days) < 4:
            return None

        last_day, mentions = days[-1]
        earlier = [value for _, value in days[:-1]]
        average = sum(earlier) / len(earlier)
        if average <= 0 or mentions < self.params.get("min_mentions", 20):
            return None

        ratio = mentions / average
        if ratio < self.params.get("spike_ratio", 2.0):
            return None
        return {"mentions": mentions, "average": round(average, 1), "ratio": round(ratio, 2),
                "mentions_date": last_day.isoformat()}

    @staticmethod
    def _mentions(symbol: str, days: int, key: str) -> list:
        """Daily mention counts as (date, value). Empty when there is no data for this ticker."""
        # Yahoo writes a share class as BRK-B, AssetFeed as BRK.B.
        identifier = re.sub(r"-([A-Z])$", r".\1", symbol)
        try:
            response = requests.get(
                API_URL,
                params={"class": "stock", "identifier": identifier, "kind": "mentions", "days": days},
                headers={"X-Api-Token": key, "Accept": "application/json"},
                timeout=10,
            )
            if response.status_code in (401, 403, 429):
                # A bad key, a window the key does not cover or a spent quota: every other ticker would fail too.
                try:
                    message = response.json()["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    message = response.reason
                raise RuntimeError(f"AssetFeed: HTTP {response.status_code}: {message}")
            response.raise_for_status()
            data = response.json()["data"]
            # A symbol AssetFeed does not list can come back matched to a look-alike, which would be another company.
            if str(data["asset"]["identifier"]).upper() != identifier.upper():
                logger.warning("No mentions for %s: matched to %s", symbol, data["asset"]["identifier"])
                return []
            series = data["series"]
            return [(date.fromisoformat(row["date"]), row["value"]) for row in series]
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            logger.warning("No mentions for %s: %s", symbol, error)
            return []
