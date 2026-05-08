from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import AgentResult


SECTOR_POOL = [
    "Technology",
    "Healthcare",
    "Consumer",
    "Finance",
    "Energy",
    "Industrial",
]

EVENT_TYPES = [
    "earnings_revision",
    "share_buyback",
    "large_order",
    "policy_tailwind",
    "insider_reduction",
    "margin_pressure",
]


@dataclass
class MarketData:
    prices: pd.DataFrame
    sectors: Dict[str, str]
    events: pd.DataFrame


class DataAgent:
    name = "Data Agent"

    def run(self, tickers: int = 40, days: int = 300, seed: int = 7) -> Tuple[AgentResult, MarketData]:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
        ticker_list = [f"Q{idx:04d}" for idx in range(1, tickers + 1)]
        sectors = {ticker: SECTOR_POOL[idx % len(SECTOR_POOL)] for idx, ticker in enumerate(ticker_list)}

        market_factor = rng.normal(0.00025, 0.008, size=days)
        sector_factors = {
            sector: rng.normal(0.0001, 0.006, size=days) for sector in SECTOR_POOL
        }

        prices = pd.DataFrame(index=dates, columns=ticker_list, dtype=float)
        event_rows = []

        for idx, ticker in enumerate(ticker_list):
            sector = sectors[ticker]
            beta = rng.uniform(0.7, 1.3)
            sector_beta = rng.uniform(0.3, 0.9)
            idio = rng.normal(0.0001, rng.uniform(0.010, 0.025), size=days)
            returns = beta * market_factor + sector_beta * sector_factors[sector] + idio

            # Inject sparse event shocks. These create weak but observable signal
            # for the downstream event and factor agents.
            event_indices = rng.choice(np.arange(30, days - 5), size=max(3, days // 65), replace=False)
            for event_idx in event_indices:
                event_type = str(rng.choice(EVENT_TYPES))
                sentiment = self._event_sentiment(event_type)
                severity = float(rng.uniform(0.3, 1.0))
                # Apply a post-announcement drift. The event is known on event_idx,
                # and the simulated price response is distributed over later days.
                # This makes the event factor testable without using future data.
                shock = sentiment * severity * rng.uniform(0.010, 0.030)
                start = min(event_idx + 1, days)
                end = min(event_idx + 8, days)
                if start < end:
                    returns[start:end] += shock / (end - start)
                event_rows.append(
                    {
                        "date": dates[event_idx],
                        "ticker": ticker,
                        "event_type": event_type,
                        "sentiment": sentiment,
                        "severity": severity,
                        "text": self._event_text(event_type, ticker, sector),
                    }
                )

            prices[ticker] = 100 * np.exp(np.cumsum(returns))

        events = pd.DataFrame(event_rows).sort_values(["date", "ticker"]).reset_index(drop=True)
        data = MarketData(prices=prices.round(4), sectors=sectors, events=events)
        result = AgentResult(
            name=self.name,
            summary=f"Generated synthetic market data for {tickers} stocks across {days} business days.",
            artifacts={"prices": data.prices, "sectors": data.sectors, "events": data.events},
            logs=[
                "Created a controlled stock universe with market, sector, and idiosyncratic components.",
                "Injected sparse corporate-event shocks so that event-driven factors can be tested.",
                "Kept the data synthetic to support public demo deployment without paid data licensing.",
            ],
        )
        return result, data

    @staticmethod
    def _event_sentiment(event_type: str) -> int:
        positive = {"earnings_revision", "share_buyback", "large_order", "policy_tailwind"}
        return 1 if event_type in positive else -1

    @staticmethod
    def _event_text(event_type: str, ticker: str, sector: str) -> str:
        templates = {
            "earnings_revision": f"{ticker} raised earnings guidance after stronger demand in {sector}.",
            "share_buyback": f"{ticker} announced a new share buyback plan.",
            "large_order": f"{ticker} disclosed a large order from a strategic customer.",
            "policy_tailwind": f"{ticker} may benefit from recent sector policy support in {sector}.",
            "insider_reduction": f"{ticker} reported insider share reduction pressure.",
            "margin_pressure": f"{ticker} reported margin pressure caused by rising costs.",
        }
        return templates[event_type]
