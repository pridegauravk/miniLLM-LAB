import torch
import torch.nn as nn


# -------------------------
# Feed Forward Network
# -------------------------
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


# -------------------------
# Transformer Block
# -------------------------
class TransformerBlock(nn.Module):

    def __init__(self, embedding_dimension, num_heads):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dimension,
            num_heads=num_heads,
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

        # GPT-style causal mask
        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length
            ),
            diagonal=1
        ).bool()

        # Masked attention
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


# -------------------------
# Complete Mini GPT
# -------------------------
class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dimension,
        max_sequence_length,
        num_heads,
        num_layers
    ):
        super().__init__()

        # Converts token IDs into embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dimension
        )

        # Gives each position its own embedding
        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dimension
        )

        # Multiple Transformer Blocks
        self.transformer_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dimension,
                    num_heads
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.final_layer_norm = nn.LayerNorm(
            embedding_dimension
        )

        # Converts embedding into vocabulary scores
        self.output_layer = nn.Linear(
            embedding_dimension,
            vocab_size
        )

    def forward(self, token_ids):

        batch_size, sequence_length = token_ids.shape

        # Token embeddings
        token_embeddings = self.token_embedding(
            token_ids
        )

        # Create positions: [0, 1, 2, ...]
        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        # Position embeddings
        position_embeddings = self.position_embedding(
            positions
        )

        # Combine token + position information
        x = token_embeddings + position_embeddings

        # Pass through Transformer Blocks
        x = self.transformer_blocks(x)

        # Final LayerNorm
        x = self.final_layer_norm(x)

        # Predict score for every word in vocabulary
        output = self.output_layer(x)

        return output


# -------------------------
# Test our Mini GPT
# -------------------------

vocab_size = 100
embedding_dimension = 8
max_sequence_length = 10
num_heads = 2
num_layers = 2


model = MiniGPT(
    vocab_size,
    embedding_dimension,
    max_sequence_length,
    num_heads,
    num_layers
)


# Example token IDs
token_ids = torch.tensor([
    [5, 12, 27, 8]
])


output = model(token_ids)


print("Input token IDs:")
print(token_ids)

print("\nInput shape:")
print(token_ids.shape)

print("\nOutput shape:")
print(output.shape)

print("\nVocabulary scores for each token:")
print(output)