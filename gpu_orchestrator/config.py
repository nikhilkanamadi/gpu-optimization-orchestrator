"""Optimization configuration for GPU workloads."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OptimizationConfig:
    """Configuration for GPU optimization of a workload."""

    device_id: int = 0
    batch_size: Optional[int] = None
    use_mixed_precision: bool = False
    pin_memory: bool = True
    num_workers: int = 0
    max_memory_fraction: Optional[float] = None  # e.g. 0.9 to leave headroom

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "batch_size": self.batch_size,
            "use_mixed_precision": self.use_mixed_precision,
            "pin_memory": self.pin_memory,
            "num_workers": self.num_workers,
            "max_memory_fraction": self.max_memory_fraction,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OptimizationConfig":
        return cls(
            device_id=d.get("device_id", 0),
            batch_size=d.get("batch_size"),
            use_mixed_precision=d.get("use_mixed_precision", False),
            pin_memory=d.get("pin_memory", True),
            num_workers=d.get("num_workers", 0),
            max_memory_fraction=d.get("max_memory_fraction"),
        )
