from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .base import AgentResult
from .data_agent import MarketData


class FactorAgent:
    name = "Factor Agent"

    def run(
        self,
        data: MarketData,
        structured_events: pd.DataFrame,
        weights: Dict[str, float] | None = None,
    ) -> AgentResult:
        if weights is None:
            weights = {
                "momentum_20d": 0.35,
                "event_score_10d": 0.50,
                "low_volatility_20d": 0.15,
            }

        prices = data.prices.copy()
        returns = prices.pct_change()
        momentum_20d = prices.pct_change(20)
        vol_20d = returns.rolling(20).std()
        low_volatility_20d = -vol_20d

        event_panel = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        if not structured_events.empty:
            for row in structured_events.itertuples(index=False):
                if row.ticker in event_panel.columns:
                    event_date = pd.Timestamp(row.date)
                    if event_date in event_panel.index:
                        event_panel.loc[event_date, row.ticker] += float(row.event_score)
        event_score_10d = event_panel.rolling(10, min_periods=1).sum()

        factors = {
            "momentum_20d": self._zscore_cross_section(momentum_20d),
            "event_score_10d": self._zscore_cross_section(event_score_10d),
            "low_volatility_20d": self._zscore_cross_section(low_volatility_20d),
        }
        composite = sum(weights[name] * factor for name, factor in factors.items())
        composite = composite.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        result = AgentResult(
            name=self.name,
            summary="Constructed cross-sectional factor scores and a weighted composite signal.",
            artifacts={"factors": factors, "composite_score": composite, "weights": weights},
            logs=[
                "Computed 20-day momentum as the primary trend-following component.",
                "Aggregated signed events over a 10-day window to model event underreaction.",
                "Added low-volatility filtering to control noise and drawdown risk.",
                "Normalized factors cross-sectionally to keep components comparable.",
            ],
        )
        return result

    @staticmethod
    def _zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0, np.nan)
        return df.sub(mean, axis=0).div(std, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
