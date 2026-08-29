import torch

A = torch.tensor([1.0, 2.0, 3.0])
B = torch.tensor([2.0, 1.0, 4.0])

score = torch.dot(A, B)

print(" Vector A:")
print(A)

print("Vector B:")
print(B)

print("Dot product:")
print(score)
