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


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dimension):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dimension,
            num_heads=2,
            batch_first=True
        )

        self.layer_norm_1 = nn.LayerNorm(
            embedding_dimension
        )

        self.feed_forward = FeedForward(
            embedding_dimension
        )

        self.layer_norm_2 = nn.LayerNorm(
            embedding_dimension
        )

    def forward(self, x):

        sequence_length = x.size(1)

        # Create GPT-style causal mask
        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length
            ),
            diagonal=1
        ).bool()

        # Multi-Head Attention with causal mask
        attention_output, _ = self.attention(
            x,
            x,
            x,
            attn_mask=mask
        )

        # Residual + LayerNorm
        x = self.layer_norm_1(
            x + attention_output
        )

        # FFN
        ffn_output = self.feed_forward(x)

        # Residual + LayerNorm
        x = self.layer_norm_2(
            x + ffn_output
        )

        return x


# Example input
x = torch.randn(1, 4, 8)

# Create Transformer Block
model = TransformerBlock(
    embedding_dimension=8
)

# Run model
output = model(x)

print("Input shape:")
print(x.shape)

print("\nOutput shape:")
print(output.shape)

print("\nOutput:")
print(output)