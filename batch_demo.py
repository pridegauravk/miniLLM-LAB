import torch

data = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120]
])

print("Data:")
print(data)

print("\nShape:")
print(data.shape)

batch_size = data.shape[0]
sequence_length = data.shape[1]

print("\nBatch Size:", batch_size)
print("Sequence Length:", sequence_length)