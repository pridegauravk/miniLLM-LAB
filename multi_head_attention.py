import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dimension, num_heads, sequence_length):
        super().__init__()

        assert embedding_dimension % num_heads == 0

        self.num_heads = num_heads
        self.head_dimension = embedding_dimension // num_heads

        self.q = nn.Linear(embedding_dimension, embedding_dimension)
        self.k = nn.Linear(embedding_dimension, embedding_dimension)
        self.v = nn.Linear(embedding_dimension, embedding_dimension)

        self.output = nn.Linear(
            embedding_dimension,
            embedding_dimension
        )

        mask = torch.tril(
            torch.ones(sequence_length, sequence_length)
        )

        self.register_buffer("mask", mask)


    def forward(self, x):

        batch_size, sequence_length, embedding_dimension = x.shape

        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)

        Q = Q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dimension
        ).transpose(1, 2)

        K = K.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dimension
        ).transpose(1, 2)

        V = V.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dimension
        ).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dimension)

        scores = scores.masked_fill(
            self.mask[:sequence_length, :sequence_length] == 0,
            float("-inf")
        )

        attention_weights = torch.softmax(scores, dim=-1)

        output = attention_weights @ V

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            embedding_dimension
        )

        output = self.output(output)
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
        return output


x = torch.randn(2, 4, 8)

model = MultiHeadAttention(
    embedding_dimension=8,
    num_heads=2,
    sequence_length=4
)
output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nOutput:")
print(output)