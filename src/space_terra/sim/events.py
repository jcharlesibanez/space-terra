from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Event:
    tick: int
    year: float
    kind: str  # sapience, settlement, extinction, launch, arrival, impact, emission, detection, ...
    text: str
    stars: list[int] = field(default_factory=list)
    civs: list[int] = field(default_factory=list)
    major: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
