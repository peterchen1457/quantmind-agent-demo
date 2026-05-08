# QuantMind Agent Demo

QuantMind is a **multi-agent stock quantitative research and simulated trading demo**. It is designed for product demonstration, research workflow validation, and GitHub/online demo submission. It does **not** provide investment advice, real-time trading signals, or guaranteed returns.

## What problem does it solve?

Traditional quantitative research workflows are fragmented:

1. Market information is scattered across prices, events, announcements, news, and sector data.
2. Factor research is slow because hypotheses, factor construction, backtesting, risk review, and report writing require repeated manual work.
3. Strategy candidates are often overfitted, unstable out of sample, or exposed to hidden risks such as high turnover, concentration, liquidity stress, and sector bias.

QuantMind demonstrates how AI agents can convert this workflow into a reproducible research loop:

`Data -> Event Understanding -> Hypothesis Generation -> Factor Construction -> Backtest -> Risk Review -> Report`

## Core architecture

The project uses a multi-agent pipeline:

- **Data Agent**: loads or generates market data, sectors, and mock corporate events.
- **Event Agent**: converts unstructured event records into structured event signals.
- **Research Agent**: produces testable factor hypotheses.
- **Factor Agent**: transforms hypotheses into computable factor scores.
- **Backtest Agent**: evaluates a long-only factor portfolio in a simulated environment.
- **Risk Agent**: checks drawdown, volatility, turnover, concentration, sector exposure, and overfitting risk.
- **Report Agent**: creates a structured research memo.

## Demo scope

This repository intentionally uses synthetic data and mock events so that the demo can run anywhere without paid data access. You can later replace the synthetic loaders with real A-share or US-stock data vendors.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## CLI run

```bash
python -m quantmind.run_pipeline --tickers 50 --days 360 --rebalance 5 --top_quantile 0.2
```

Outputs will be saved under `outputs/`.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload all files in this folder.
3. Go to Streamlit Community Cloud.
4. Select the repository.
5. Set the app entry point to `app.py`.
6. Deploy.

## Replace mock data with real data

The intended extension point is:

- `quantmind/agents/data_agent.py`

Replace `generate_synthetic_market_data()` with your real data loader. Keep the same return fields:

- `prices`: DataFrame indexed by date, columns as tickers.
- `sectors`: mapping from ticker to sector.
- `events`: DataFrame with `date`, `ticker`, `event_type`, `sentiment`, `severity`, and `text`.

## Safety and compliance note

This project is for quantitative research automation and simulated backtesting only. It should not be presented as automatic real-money trading, personalized financial advice, or a system that guarantees investment performance.

## License

MIT License. See `LICENSE`.
