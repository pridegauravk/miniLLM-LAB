import torch

tokens = [10, 20, 30, 40, 50, 60]

data = torch.tensor(tokens)

print("Token IDs:")
print(data)

print("Shape:")
print(data.shape)

print("Data type:")
print(data.dtype)