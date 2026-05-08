from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class AgentResult:
    """Standard result object returned by each agent.

    The `logs` field is intentionally concise. It is a product-facing reasoning
    trace rather than hidden chain-of-thought.
    """

    name: str
    summary: str
    artifacts: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)
