import torch

A = torch.ones(3)
B = torch.zeros(2)

C = torch.cat([A, B], axis=0)
print("Concatenated Tensor:", C)