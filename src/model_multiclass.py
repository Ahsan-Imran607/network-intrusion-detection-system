
import torch
import torch.nn as nn 


class NetGuardMulticlass(nn.Module):

    def __init__(self, input_features=70, num_classes=8):
        super().__init__() 

        self.layer1 = nn.Linear(input_features, 128)
        self.layer2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.layer1(x)
        x = self.relu(x)

        x = self.layer2(x)
        x = self.relu(x)

        x = self.output(x)

        return x
