import torch
import torch.nn as nn

device = "cuda"
output_mlp = nn.Sequential(
    nn.Linear(2304, 2304),
    nn.SiLU(),
    nn.Linear(2304, 256),
    nn.LayerNorm(256)
).to(device)


ts = torch.randn((80,2304)).to(device)
print(output_mlp(ts).shape)