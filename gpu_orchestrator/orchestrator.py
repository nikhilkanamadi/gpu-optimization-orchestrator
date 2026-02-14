"""Orchestrator: run workloads with GPU optimization and optional scheduling."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Union

from gpu_orchestrator.config import OptimizationConfig
from gpu_orchestrator.monitor import GPUMonitor


class GPUOrchestrator:
    """
    Orchestrates GPU-optimized execution of workloads.

    - Monitors GPU resources and picks a device (or uses config).
    - Injects optimization environment/config for child processes.
    - Can run a Python callable in-process with optimization context, or
      run a subprocess (e.g. training script) with CUDA_VISIBLE_DEVICES and hints.
    """

    def __init__(self, monitor: Optional[GPUMonitor] = None):
        self.monitor = monitor or GPUMonitor()

    def suggest_config(
        self,
        prefer_device_id: Optional[int] = None,
        min_free_mb: float = 512,
    ) -> OptimizationConfig:
        """
        Suggest an OptimizationConfig based on current GPU state.
        If prefer_device_id is set and that device has enough free memory, use it.
        Otherwise pick the device with the most free memory.
        """
        device_id = prefer_device_id
        if device_id is None:
            device_id = self.monitor.best_device_for_workload(min_free_mb=min_free_mb)
        if device_id is None:
            device_id = 0
        return OptimizationConfig(device_id=device_id, pin_memory=True)

    def run_with_config(
        self,
        fn: Callable[[], None],
        config: OptimizationConfig,
    ) -> None:
        """
        Run a callable in the current process with GPU optimization context:
        - CUDA_VISIBLE_DEVICES set so PyTorch sees only the chosen device
        - Optional torch memory fraction if set in config
        """
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(config.device_id)

        # Restore after run; we need to run fn in a way that sees env.
        # Subprocess is more reliable for env; for in-process we set os.environ.
        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(config.device_id)
            if config.max_memory_fraction is not None:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.set_per_process_memory_fraction(config.max_memory_fraction, 0)
            fn()
        finally:
            if old_cuda is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda
            else:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def run_script(
        self,
        script_path: Union[str, Path],
        config: OptimizationConfig,
        extra_args: Optional[list] = None,
        python: Optional[str] = None,
    ) -> int:
        """
        Run a Python script as a subprocess with orchestration:
        - CUDA_VISIBLE_DEVICES set to config.device_id
        - GPU_OPTIMIZATION_CONFIG env var set (JSON-like or YAML for script to read)
        Returns the process return code.
        """
        script_path = Path(script_path)
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(config.device_id)
        # Simple string config for scripts that want to read it
        import json
        env["GPU_OPTIMIZATION_CONFIG"] = json.dumps(config.to_dict())

        cmd = [python or sys.executable, str(script_path)]
        if extra_args:
            cmd.extend(extra_args)

        result = subprocess.run(cmd, env=env)
        return result.returncode

    def run_training(
        self,
        script_path: Union[str, Path],
        device_id: Optional[int] = None,
        batch_size: Optional[int] = None,
        mixed_precision: bool = False,
        extra_args: Optional[list] = None,
    ) -> int:
        """
        Convenience: run a training script with suggested or given optimization.
        """
        config = self.suggest_config(prefer_device_id=device_id)
        if batch_size is not None:
            config.batch_size = batch_size
        config.use_mixed_precision = mixed_precision
        return self.run_script(script_path, config, extra_args=extra_args)
