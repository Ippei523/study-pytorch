import torch

torch.manual_seed(1)
t1 = 2 * torch.rand(5, 2) - 1
t2 = torch.normal(mean=0, std=1, size=(5, 2))

print(t1)
print(t2)

# 要素ごとの乗算
t3 = torch.multiply(t1, t2)

print(t3)

# 行ごとの平均
t4 = torch.mean(t1, axis=0)
print(t4)

# 行列の積
t5 = torch.matmul(t1, torch.transpose(t2, 0, 1))
print(t5)

# 列ベクトルと行ベクトルの積
t6 = torch.matmul(torch.transpose(t1, 0, 1), t2)
print(t6)

# L2ノルムの計算
norm_t1 = torch.linalg.norm(t1, ord=2, dim=1)
print(norm_t1)
