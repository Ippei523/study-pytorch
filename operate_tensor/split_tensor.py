import torch

t = torch.rand(5)
print("Original Tensor:", t)

t_splits = torch.split(t, split_size_or_sections=[3,2])
[print("Splitted Tensors:", item) for item in t_splits]
