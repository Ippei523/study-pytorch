import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

model = nn.Sequential(
    nn.Linear(2, 1),
    nn.Sigmoid(),
)

print(model)

lose_fn = nn.BCELoss()
print(lose_fn)

optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
print(optimizer)

