# GPU Optimization Orchestrator

Orchestrate GPU workloads with **monitoring**, **device selection**, and **optimization hints** so training and inference run on the right device with the right settings.

## What it does

- **Monitor** GPU utilization and memory across all devices (NVML or PyTorch CUDA).
- **Suggest** the best device for a new workload (e.g. most free memory).
- **Orchestrate** execution: run your scripts with `CUDA_VISIBLE_DEVICES` and optional config (batch size, mixed precision, etc.) injected via environment.

Use it from the CLI or as a Python library to drive your own orchestration logic.

## Requirements

- Python 3.9+
- NVIDIA GPU with CUDA (for real GPU use)
- Optional: `nvidia-ml-py` for detailed monitoring; otherwise PyTorch CUDA is used when available

## Install

```bash
cd gpu-orchestration
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### CLI

**Show GPU status and suggested device:**

```bash
python cli.py status
```

**Run a script with orchestration (auto device or specific device):**

```bash
python cli.py run examples/example_training.py
python cli.py run examples/example_training.py -d 0 --batch-size 32 --mixed-precision
```

### Python API

```python
from gpu_orchestrator import GPUMonitor, GPUOrchestrator
from gpu_orchestrator.config import OptimizationConfig

# Monitor
monitor = GPUMonitor()
for stats in monitor.get_all_stats():
    print(f"GPU {stats.device_id}: {stats.memory_used_mb:.0f} / {stats.memory_total_mb:.0f} MB")
best = monitor.best_device_for_workload(min_free_mb=512)

# Orchestrate
orchestrator = GPUOrchestrator()
config = orchestrator.suggest_config(prefer_device_id=best)
orchestrator.run_script("train.py", config, extra_args=["--epochs", "10"])
```

### Using config in your training script

When you run a script via `orchestrator.run_script()` or `cli.py run`, the orchestrator sets:

- `CUDA_VISIBLE_DEVICES` to the chosen device index.
- `GPU_OPTIMIZATION_CONFIG` to a JSON string with `device_id`, `batch_size`, `use_mixed_precision`, `pin_memory`, etc.

Your script can read it:

```python
import os, json
config = json.loads(os.environ.get("GPU_OPTIMIZATION_CONFIG", "{}"))
device_id = config.get("device_id", 0)
batch_size = config.get("batch_size", 16)
```

## Project structure

```
gpu-orchestration/
├── README.md
├── requirements.txt
├── cli.py
├── gpu_orchestrator/
│   ├── __init__.py
│   ├── config.py      # OptimizationConfig
│   ├── monitor.py     # GPUMonitor
│   └── orchestrator.py # GPUOrchestrator
└── examples/
    └── example_training.py
```

## Adding to GitHub

1. Create a new repository on GitHub (e.g. `gpu-optimization-orchestrator`).
2. From the project folder:

```bash
cd /path/to/gpu-orchestration
git init
git add .
git commit -m "Initial commit: GPU optimization orchestration"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/gpu-optimization-orchestrator.git
git push -u origin main
```

## License

MIT
