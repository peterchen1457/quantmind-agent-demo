from __future__ import annotations

from datetime import datetime
from typing import Dict, List

from .base import AgentResult


class ReportAgent:
    name = "Report Agent"

    def run(
        self,
        hypotheses: List[Dict],
        metrics: Dict[str, float],
        sector_exposure: Dict[str, float],
        warnings: List[str],
    ) -> AgentResult:
        report = self._build_report(hypotheses, metrics, sector_exposure, warnings)
        result = AgentResult(
            name=self.name,
            summary="Generated a structured quant research memo.",
            artifacts={"report_markdown": report},
            logs=[
                "Summarized hypotheses, validation results, and risk diagnostics.",
                "Separated research conclusion from investment recommendation.",
                "Listed next actions for another agent iteration.",
            ],
        )
        return result

    @staticmethod
    def _pct(value: float) -> str:
        return f"{value * 100:.2f}%"

    def _build_report(
        self,
        hypotheses: List[Dict],
        metrics: Dict[str, float],
        sector_exposure: Dict[str, float],
        warnings: List[str],
    ) -> str:
        lines = [
            "# QuantMind Simulated Research Report",
            "",
            f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Scope",
            "This memo is generated from synthetic data for quantitative research workflow demonstration. It is not investment advice.",
            "",
            "## Hypotheses Tested",
        ]
        for item in hypotheses:
            lines.extend(
                [
                    f"### {item['name']}",
                    f"- Claim: {item['claim']}",
                    f"- Test: {item['test']}",
                    f"- Main risk: {item['risk']}",
                ]
            )
        lines.extend(
            [
                "",
                "## Backtest Metrics",
                f"- Annualized return: {self._pct(metrics['annualized_return'])}",
                f"- Annualized volatility: {self._pct(metrics['annualized_volatility'])}",
                f"- Sharpe ratio: {metrics['sharpe_ratio']:.2f}",
                f"- Max drawdown: {self._pct(metrics['max_drawdown'])}",
                f"- Average turnover: {metrics['average_turnover']:.3f}",
                f"- Concentration HHI: {metrics['concentration_hhi']:.3f}",
                "",
                "## Latest Sector Exposure",
            ]
        )
        for sector, exposure in sector_exposure.items():
            lines.append(f"- {sector}: {self._pct(exposure)}")
        lines.extend(["", "## Risk Review"])
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.extend(
            [
                "",
                "## Next Iteration",
                "1. Run parameter sensitivity tests for rebalance frequency and quantile threshold.",
                "2. Add out-of-sample and walk-forward validation.",
                "3. Add sector-neutral or beta-neutral portfolio constraints.",
                "4. Replace synthetic events with licensed announcement/news data before production research.",
            ]
        )
        return "\n".join(lines)
