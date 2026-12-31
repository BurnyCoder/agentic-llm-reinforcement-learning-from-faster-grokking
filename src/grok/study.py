"""The fixed study design in reports/runs.md. IDs also isolate checkpoints."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    number: int
    harness: str
    interface: str
    knowledge: str
    live: bool
    target: str


def experiment(number: int) -> Experiment:
    """Map a column-major ID to its treatment, including the later stability test."""
    if type(number) is not int or not 1 <= number <= 52:
        raise ValueError("Choose an experiment from 1 through 52")
    column, row = divmod(number - 1, 13)
    return Experiment(number, "pi" if column < 2 else "custom",
                      "matched" if column % 2 else "native",
                      ("general", "specific", "unrestricted")[(row % 6)//2],
                      6 <= row < 12,
                      "stable" if row == 12 else ("generalization", "grokking")[row % 2])


def experiments():
    """Yield every independent training job in registration order."""
    return (experiment(i) for i in range(1, 53))
