import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dimension):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                embedding_dimension,
                embedding_dimension * 4
            ),

            nn.ReLU(),

            nn.Linear(
                embedding_dimension * 4,
                embedding_dimension
            )
        )

    def forward(self, x):
        return self.network(x)


x = torch.randn(1, 4, 8)

model = FeedForward(embedding_dimension=8)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nOutput:")
print(output)