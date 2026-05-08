from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .base import AgentResult


class RiskAgent:
    name = "Risk Agent"

    def run(self, daily: pd.DataFrame, weights: pd.DataFrame, sectors: Dict[str, str]) -> AgentResult:
        net = daily["net_return"].fillna(0.0)
        equity = daily["equity"].fillna(1.0)
        ann_return = float(equity.iloc[-1] ** (252 / max(len(equity), 1)) - 1)
        ann_vol = float(net.std() * np.sqrt(252))
        sharpe = float(ann_return / ann_vol) if ann_vol > 0 else 0.0
        running_max = equity.cummax()
        drawdown = equity / running_max - 1
        max_drawdown = float(drawdown.min())
        avg_turnover = float(daily["turnover"].mean())
        latest_weight = weights.iloc[-1]
        concentration = float((latest_weight**2).sum())

        sector_exposure = {}
        for ticker, weight in latest_weight.items():
            sector = sectors.get(ticker, "Unknown")
            sector_exposure[sector] = sector_exposure.get(sector, 0.0) + float(weight)
        sector_exposure = dict(sorted(sector_exposure.items(), key=lambda item: item[1], reverse=True))

        warnings = []
        if max_drawdown < -0.20:
            warnings.append("Max drawdown is larger than 20%; strategy requires stricter risk control.")
        if avg_turnover > 0.60:
            warnings.append("Average turnover is high; transaction cost sensitivity should be tested.")
        if concentration > 0.12:
            warnings.append("Portfolio concentration is high; reduce max single-name exposure.")
        if sector_exposure and max(sector_exposure.values()) > 0.45:
            warnings.append("Sector exposure is concentrated; add sector-neutral constraints.")
        if sharpe < 0.5:
            warnings.append("Sharpe ratio is weak in this simulation; factor assumptions need revision.")
        if not warnings:
            warnings.append("No critical risk flags under current synthetic simulation settings.")

        metrics = {
            "annualized_return": ann_return,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "average_turnover": avg_turnover,
            "concentration_hhi": concentration,
        }

        result = AgentResult(
            name=self.name,
            summary="Computed portfolio risk metrics and generated risk-control warnings.",
            artifacts={"metrics": metrics, "drawdown": drawdown, "sector_exposure": sector_exposure, "warnings": warnings},
            logs=[
                "Measured return, volatility, Sharpe ratio, and maximum drawdown.",
                "Checked implementation-level risks including turnover and concentration.",
                "Computed latest sector exposure to identify hidden style or industry bias.",
                "Generated risk warnings for the next strategy iteration.",
            ],
        )
        return result
