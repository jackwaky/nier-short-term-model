from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file

from metnet3 import MetNet3

MODEL_WEIGHTS_PATH = Path(__file__).resolve().with_name("model.safetensors")

# Input shape
WINDOW_SIZE = 3
N_INPUT_VARIABLES = 39  # CMAQ + WRF channels per step
GRID_HEIGHT = 82
GRID_WIDTH = 67

# MetNet3 configuration
METNET3_KWARGS: Dict[str, object] = {
    "concat_time_to_input": True,
    "n_start_channels": 128,
    "resnet_block_depth": 2,
    "n_heads": 32,
    "dim_head": 32,
    "vit_block_depth": 1,
    "mbconv_expansion_rate": 4,
    "mbconv_shrinkage_rate": 0.25,
    "dropout": 0.1,
    "num_register_tokens": 4,
    "pm25_boundaries": [6, 9, 12, 15, 19, 23, 28, 35, 52, 75],
    "pm10_boundaries": [15, 20, 25, 30, 35, 40, 50, 80, 100, 150],
    "end_lead_time": 73,
    "direct_regional": False,
    "ignore_backbone": False,
}


def build_input_sample() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(WINDOW_SIZE, N_INPUT_VARIABLES, GRID_HEIGHT, GRID_WIDTH)


def load_model_weights(model: torch.nn.Module):
    if not MODEL_WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Weight file not found: {MODEL_WEIGHTS_PATH}")
    state_dict = load_file(str(MODEL_WEIGHTS_PATH))
    model.load_state_dict(state_dict, strict=False)

def main():
    print("Instantiating MetNet3 with model config values.")
    model = MetNet3(input_sample=build_input_sample(), **METNET3_KWARGS)
    model.eval()
    load_model_weights(model)
    print("Model loaded successfully.")

if __name__ == "__main__":
    main()

