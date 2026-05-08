from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List

import pandas as pd

from .agents import (
    BacktestAgent,
    DataAgent,
    EventAgent,
    FactorAgent,
    ReportAgent,
    ResearchAgent,
    RiskAgent,
)
from .agents.backtest_agent import BacktestConfig
from .agents.base import AgentResult


def run_quantmind_pipeline(
    tickers: int = 40,
    days: int = 300,
    seed: int = 7,
    rebalance: int = 5,
    top_quantile: float = 0.20,
    max_weight: float = 0.10,
    transaction_cost_bps: float = 5.0,
    weights: Dict[str, float] | None = None,
) -> Dict:
    """Run the full QuantMind multi-agent pipeline."""

    agent_results: List[AgentResult] = []

    data_result, market_data = DataAgent().run(tickers=tickers, days=days, seed=seed)
    agent_results.append(data_result)

    event_result = EventAgent().run(market_data)
    agent_results.append(event_result)

    research_result = ResearchAgent().run()
    agent_results.append(research_result)

    factor_result = FactorAgent().run(
        market_data,
        event_result.artifacts["events_structured"],
        weights=weights,
    )
    agent_results.append(factor_result)

    config = BacktestConfig(
        rebalance=rebalance,
        top_quantile=top_quantile,
        max_weight=max_weight,
        transaction_cost_bps=transaction_cost_bps,
    )
    backtest_result = BacktestAgent().run(
        market_data,
        factor_result.artifacts["composite_score"],
        config=config,
    )
    agent_results.append(backtest_result)

    risk_result = RiskAgent().run(
        backtest_result.artifacts["daily"],
        backtest_result.artifacts["weights"],
        market_data.sectors,
    )
    agent_results.append(risk_result)

    report_result = ReportAgent().run(
        research_result.artifacts["hypotheses"],
        risk_result.artifacts["metrics"],
        risk_result.artifacts["sector_exposure"],
        risk_result.artifacts["warnings"],
    )
    agent_results.append(report_result)

    return {
        "agent_results": agent_results,
        "market_data": market_data,
        "events_structured": event_result.artifacts["events_structured"],
        "hypotheses": research_result.artifacts["hypotheses"],
        "factors": factor_result.artifacts["factors"],
        "composite_score": factor_result.artifacts["composite_score"],
        "daily": backtest_result.artifacts["daily"],
        "portfolio_weights": backtest_result.artifacts["weights"],
        "risk_metrics": risk_result.artifacts["metrics"],
        "drawdown": risk_result.artifacts["drawdown"],
        "sector_exposure": risk_result.artifacts["sector_exposure"],
        "warnings": risk_result.artifacts["warnings"],
        "report_markdown": report_result.artifacts["report_markdown"],
    }


def agent_trace_table(results: List[AgentResult]) -> pd.DataFrame:
    rows = []
    for idx, result in enumerate(results, start=1):
        rows.append(
            {
                "Step": idx,
                "Agent": result.name,
                "Summary": result.summary,
                "Trace": " | ".join(result.logs),
            }
        )
    return pd.DataFrame(rows)
