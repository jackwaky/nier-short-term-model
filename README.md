# NIER Short-term team model load example

The script uses a MetNet3 arguments, instantiates the model with the expected input shape, loads `model.safetensors`.

## Files

- `maxvit.py`: Contains the MaxViT implementation.
- `metnet3.py`: Contains the MetNet3 implementation.
- `main.py`: Example script to load the model.


## Code Preview

### 1. Loading the model

```python
import torch
from safetensors.torch import load_file
from metnet3 import MetNet3

WINDOW_SIZE = 3
N_VARIABLES = 39
HEIGHT, WIDTH = 82, 67

input_sample = torch.randn(WINDOW_SIZE, N_VARIABLES, HEIGHT, WIDTH)
model_kwargs = {...}  # see METNET3_KWARGS in main.py

model = MetNet3(input_sample=input_sample, **model_kwargs)
state_dict = load_file("model.safetensors")
model.load_state_dict(state_dict, strict=False)
model.eval()
```

### 2. Expected data shapes

- `input (x)`: `(window_size, n_variables, height, width)` — stacked CMAQ + WRF tensors.

## Command

Run the example script:

```bash
python main.py
```

## Dependencies

Ensure you have the following packages installed:
- torch
- einops
- safetensors

