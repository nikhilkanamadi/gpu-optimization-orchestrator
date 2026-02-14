"""
Example: training script that reads GPU_OPTIMIZATION_CONFIG from the orchestrator.

Run with:
  python cli.py run examples/example_training.py
  python cli.py run examples/example_training.py -d 0 --batch-size 32
"""

import os
import json


def main():
    # Read config injected by the orchestrator (when run via cli.py run)
    config_str = os.environ.get("GPU_OPTIMIZATION_CONFIG", "{}")
    try:
        config = json.loads(config_str)
    except json.JSONDecodeError:
        config = {}

    device_id = config.get("device_id", 0)
    batch_size = config.get("batch_size") or 16
    use_mixed_precision = config.get("use_mixed_precision", False)

    print("GPU Optimization Orchestrator - Example Training")
    print("=" * 50)
    print(f"  Device ID:        {device_id}")
    print(f"  Batch size:       {batch_size}")
    print(f"  Mixed precision:  {use_mixed_precision}")
    print("=" * 50)

    # In a real script you would:
    #   import torch
    #   device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    #   loader = DataLoader(..., batch_size=batch_size, pin_memory=config.get("pin_memory", True))
    #   if use_mixed_precision: scaler = torch.cuda.amp.GradScaler()
    #   ...

    print("(This is a demo; no actual training runs.)")
    print("Done.")


if __name__ == "__main__":
    main()
