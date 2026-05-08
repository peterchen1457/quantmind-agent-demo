from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import agent_trace_table, run_quantmind_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuantMind multi-agent demo pipeline.")
    parser.add_argument("--tickers", type=int, default=40)
    parser.add_argument("--days", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rebalance", type=int, default=5)
    parser.add_argument("--top_quantile", type=float, default=0.20)
    parser.add_argument("--max_weight", type=float, default=0.10)
    parser.add_argument("--transaction_cost_bps", type=float, default=5.0)
    parser.add_argument("--output", type=str, default="outputs")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_quantmind_pipeline(
        tickers=args.tickers,
        days=args.days,
        seed=args.seed,
        rebalance=args.rebalance,
        top_quantile=args.top_quantile,
        max_weight=args.max_weight,
        transaction_cost_bps=args.transaction_cost_bps,
    )

    result["daily"].to_csv(output_dir / "backtest_daily.csv")
    result["events_structured"].to_csv(output_dir / "events_structured.csv", index=False)
    agent_trace_table(result["agent_results"]).to_csv(output_dir / "agent_trace.csv", index=False)
    (output_dir / "research_report.md").write_text(result["report_markdown"], encoding="utf-8")

    print("QuantMind pipeline completed.")
    print(f"Outputs saved to: {output_dir.resolve()}")
    print("Risk metrics:")
    for key, value in result["risk_metrics"].items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
