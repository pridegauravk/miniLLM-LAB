import torch


# Load trained model data
data = torch.load(
    "mini_gpt_model.pth"
)


print("All saved parameters:\n")

for name, value in data.items():
    print(name)
    print("Shape:", value.shape)
    print("Values:")
    print(value)
    print("-" * 50)