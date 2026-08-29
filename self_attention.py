import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, embedding_dimension, sequence_length):
        super().__init__()

        self.q = nn.Linear(embedding_dimension, embedding_dimension)
        self.k = nn.Linear(embedding_dimension, embedding_dimension)
        self.v = nn.Linear(embedding_dimension, embedding_dimension)

        self.embedding_dimension = embedding_dimension

        mask = torch.tril(torch.ones(sequence_length, sequence_length))
        self.register_buffer("mask", mask)


    def forward(self, x):

        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(self.embedding_dimension)

        scores = scores.masked_fill(
            self.mask[:scores.size(-2), :scores.size(-1)] == 0,
            float("-inf")
        )

        attention_weights = torch.softmax(scores, dim=-1)

        output = attention_weights @ V

        return output


x = torch.randn(2, 4, 8)

model = SelfAttention(
    embedding_dimension=8,
    sequence_length=4
)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nOutput:")
print(output)