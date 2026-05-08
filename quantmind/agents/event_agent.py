from __future__ import annotations

import pandas as pd

from .base import AgentResult
from .data_agent import MarketData


class EventAgent:
    name = "Event Agent"

    def run(self, data: MarketData) -> AgentResult:
        events = data.events.copy()
        if events.empty:
            events["event_score"] = []
        else:
            events["event_score"] = events["sentiment"] * events["severity"]
            events["event_bucket"] = pd.cut(
                events["event_score"],
                bins=[-1.01, -0.6, -0.2, 0.2, 0.6, 1.01],
                labels=["strong_negative", "negative", "neutral", "positive", "strong_positive"],
            )

        event_counts = events["event_type"].value_counts().to_dict() if not events.empty else {}
        result = AgentResult(
            name=self.name,
            summary=f"Structured {len(events)} corporate-event records into signed event signals.",
            artifacts={"events_structured": events, "event_counts": event_counts},
            logs=[
                "Mapped event direction and severity into a signed score.",
                "Grouped events into positive and negative signal buckets for factor construction.",
                "Prepared event scores at ticker-date granularity for later rolling aggregation.",
            ],
        )
        return result
