import torch

torch.manual_seed(1)

t = torch.rand(6)

print("Original Tensor:", t)

t_splits = torch.split(t, 3)

# 同じサイズでの分割
[item.numpy() for item in t_splits]
[print("Splitted Tensors:", item) for item in t_splits]
