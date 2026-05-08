from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .base import AgentResult
from .data_agent import MarketData


@dataclass
class BacktestConfig:
    rebalance: int = 5
    top_quantile: float = 0.20
    max_weight: float = 0.10
    transaction_cost_bps: float = 5.0


class BacktestAgent:
    name = "Backtest Agent"

    def run(self, data: MarketData, composite_score: pd.DataFrame, config: BacktestConfig) -> AgentResult:
        prices = data.prices.copy()
        returns = prices.pct_change().fillna(0.0)
        dates = prices.index
        tickers = list(prices.columns)

        weights = pd.DataFrame(0.0, index=dates, columns=tickers)
        last_weight = pd.Series(0.0, index=tickers)
        turnovers = []

        for i, date in enumerate(dates):
            if i < 25:
                weights.loc[date] = last_weight
                turnovers.append(0.0)
                continue

            if i % config.rebalance == 0:
                scores = composite_score.loc[date].dropna()
                n_select = max(1, int(np.ceil(len(scores) * config.top_quantile)))
                selected = scores.nlargest(n_select).index.tolist()
                new_weight = pd.Series(0.0, index=tickers)
                raw_weight = 1.0 / len(selected)
                capped_weight = min(raw_weight, config.max_weight)
                new_weight[selected] = capped_weight
                if new_weight.sum() > 0:
                    new_weight = new_weight / new_weight.sum()
                turnover = float((new_weight - last_weight).abs().sum())
                last_weight = new_weight
            else:
                turnover = 0.0

            weights.loc[date] = last_weight
            turnovers.append(turnover)

        shifted_weights = weights.shift(1).fillna(0.0)
        gross_returns = (shifted_weights * returns).sum(axis=1)
        cost = pd.Series(turnovers, index=dates) * (config.transaction_cost_bps / 10000.0)
        net_returns = gross_returns - cost
        equity = (1.0 + net_returns).cumprod()

        daily = pd.DataFrame(
            {
                "gross_return": gross_returns,
                "transaction_cost": cost,
                "net_return": net_returns,
                "equity": equity,
                "turnover": turnovers,
            }
        )

        result = AgentResult(
            name=self.name,
            summary="Completed long-only simulated backtest using composite factor ranking.",
            artifacts={"daily": daily, "weights": weights, "config": config},
            logs=[
                f"Selected the top {config.top_quantile:.0%} stocks by composite score on each rebalance date.",
                f"Applied a per-position max weight of {config.max_weight:.0%} and normalized portfolio weights.",
                f"Deducted transaction costs at {config.transaction_cost_bps:.1f} bps per unit of turnover.",
                "Used next-day returns after signal formation to avoid direct look-ahead leakage.",
            ],
        )
        return result
