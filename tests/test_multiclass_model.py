
import torch
import   sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.model_multiclass import NetGuardMulticlass


model = NetGuardMulticlass(input_features=70, num_classes=8)

# Simulate a batch of 5 network records
sample_input = torch.randn(5, 70)

output = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Model test passed!")
