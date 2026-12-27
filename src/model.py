
# ============================================================
# NETGUARD AI
# PHASE 3: NEURAL NETWORK MODEL
# Architecture: Multi-Layer Perceptron (MLP)
# ============================================================

import torch 
import torch.nn as nn 


class NetGuardMLP(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        # First hidden layer
        self.layer1 = nn.Linear(
            input_features,
            128
        )

        # Second hidden layer
        self.layer2 = nn.Linear(
            128,
            64
        )

        # Output layer
        self.output = nn.Linear(
            64,
            1
        )

        # Activation function
        self.relu = nn.ReLU()


    def forward(self, x):

        # Input -> Hidden Layer 1
        x = self.layer1(x)

        # Apply ReLU
        x = self.relu(x)

        # Hidden Layer 1 -> Hidden Layer 2
        x = self.layer2(x)

        # Apply ReLU
        x = self.relu(x)

        # Hidden Layer 2 -> Output
        x = self.output(x)

        return x


# ============================================================
# MODEL INFORMATION
# ============================================================

if __name__ == "__main__":

    # Example input with 75 features
    # This is only an architecture test, not real dataset data.

    example_input = torch.randn(8, 75)

    model = NetGuardMLP(input_features=75)

    output = model(example_input)

    print("NETGUARD AI - MODEL TEST")
    print("=" * 40)

    print("Input shape:", example_input.shape)

    print("Output shape:", output.shape)

    print("\nModel architecture:")
    print(model)

    print("\nTotal trainable parameters:")

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(total_parameters)
