"""GPU resource monitoring for orchestration."""

from dataclasses import dataclass
from typing import List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUStats:
    """Snapshot of a single GPU's stats."""

    device_id: int
    name: str
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    utilization_pct: Optional[int] = None  # 0-100 if available

    @property
    def memory_used_fraction(self) -> float:
        if self.memory_total_mb <= 0:
            return 0.0
        return self.memory_used_mb / self.memory_total_mb


class GPUMonitor:
    """
    Monitor GPU utilization and memory across devices.
    Uses NVML when available, falls back to PyTorch CUDA when possible.
    """

    def __init__(self):
        if NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
            except Exception:
                pass

    def __del__(self):
        if NVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def get_device_count(self) -> int:
        """Return number of visible GPU devices."""
        if TORCH_AVAILABLE and torch.cuda.is_available():
            return torch.cuda.device_count()
        if NVML_AVAILABLE:
            try:
                return pynvml.nvmlDeviceGetCount()
            except Exception:
                pass
        return 0

    def get_stats(self, device_id: int) -> Optional[GPUStats]:
        """Get stats for a single GPU by device index."""
        if NVML_AVAILABLE:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = None
                try:
                    util_ret = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    util = util_ret.gpu
                except Exception:
                    pass
                return GPUStats(
                    device_id=device_id,
                    name=name,
                    memory_total_mb=mem.total / (1024 ** 2),
                    memory_used_mb=mem.used / (1024 ** 2),
                    memory_free_mb=mem.free / (1024 ** 2),
                    utilization_pct=util,
                )
            except Exception:
                pass

        if TORCH_AVAILABLE and torch.cuda.is_available() and device_id < torch.cuda.device_count():
            torch.cuda.set_device(device_id)
            name = torch.cuda.get_device_name(device_id)
            total = torch.cuda.get_device_properties(device_id).total_memory
            allocated = torch.cuda.memory_allocated(device_id)
            reserved = torch.cuda.memory_reserved(device_id)
            mb = 1 / (1024 ** 2)
            return GPUStats(
                device_id=device_id,
                name=name,
                memory_total_mb=total * mb,
                memory_used_mb=allocated * mb,
                memory_free_mb=(total - reserved) * mb,
                utilization_pct=None,
            )
        return None

    def get_all_stats(self) -> List[GPUStats]:
        """Get stats for all GPUs."""
        n = self.get_device_count()
        result = []
        for i in range(n):
            s = self.get_stats(i)
            if s:
                result.append(s)
        return result

    def best_device_for_workload(self, min_free_mb: float = 512) -> Optional[int]:
        """
        Return device index with most free memory (above min_free_mb), or None.
        Useful for orchestrating which GPU to assign a new job to.
        """
        stats = self.get_all_stats()
        candidates = [s for s in stats if s.memory_free_mb >= min_free_mb]
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.memory_free_mb).device_id
