"""Zero-friction import shim for sandboxed bash Python scripts in Arm 3.

Example inside bash:
    python3 -c 'import s1_helper; print(s1_helper.noul(["mobilization fee"], "Is this overhead?"))'
"""

from harness.s1_cli import classify_sqlite_column, score_sqlite_noul
from harness.system1 import System1Client


def get_client(base_url: str | None = None, backend: str = "laya") -> System1Client:
    return System1Client(backend=backend, base_url=base_url)


def noul(items: list[str], statement: str, batch_size: int = 32) -> list[float]:
    return [r.probability for r in get_client().noul_batch(items, statement, batch_size=batch_size)]


def classify(
    items: list[str],
    choices: list[str] | dict[str, str],
    question: str,
    batch_size: int = 32,
) -> list[dict]:
    return [
        {"choice": r.choice, "confidence": r.answer_confidence, "probabilities": r.probabilities}
        for r in get_client().classify_batch(items, choices=choices, question=question, batch_size=batch_size)
    ]


__all__ = [
    "System1Client",
    "get_client",
    "noul",
    "classify",
    "score_sqlite_noul",
    "classify_sqlite_column",
]
