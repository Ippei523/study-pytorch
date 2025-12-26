import torch
import numpy as np

np.set_printoptions(precision=3)
a = [1, 2, 3]
b = np.array([4, 5, 6], dtype=np.int32)

# テンソルを List と NumPy 配列から作成
t_a = torch.tensor(a)
t_b = torch.from_numpy(b)
print("List to Tensor:", t_a)
print("NumPy to Tensor:", t_b)

# すべての要素が1のテンソルを作成 / 2行3列
t_ones = torch.ones((2, 3))
t_ones.shape
print("Ones Tensor Shape:", t_ones)

# 乱数で初期化されたテンソルを作成 / 2行3列
rand_tensor = torch.rand((2, 3))
print(rand_tensor)

# テンソルのデータ型を変更
t_a_new = t_a.to(torch.int64)
print(t_a_new.dtype)

# テンソルの転置
t = torch.rand((2, 3))
t_tr = torch.transpose(t, 0, 1)
print(t.shape, " ---> ", t_tr.shape)

# テンソルの形状変更
t_zero = torch.zeros(30)
t_reshape = t_zero.reshape(5,6)
print(t_zero.shape, " ---> ", t_reshape.shape)

# 不要な次元の削除
t_zero_2 = torch.zeros(1, 2, 1, 4, 1)
# 次元2を削除
t_sqz = torch.squeeze(t_zero_2, 2)
print(t_zero_2.shape, " ---> ", t_sqz.shape)
