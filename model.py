import torch
import torch.nn as nn

# Vocabulary contains 10 tokens
vocab_size = 10

# Each token is represented by 128 numbers
embedding_dimension = 128

# Create the embedding layer
embedding = nn.Embedding(
    vocab_size,
    embedding_dimension
)

# Example token IDs
token_ids = torch.tensor([1, 4, 7, 2])

# Convert token IDs into embedding vectors
vectors = embedding(token_ids)

print("Token IDs:")
print(token_ids)

print("\nEmbedding shape:")
print(vectors.shape)

print("\nFirst token embedding:")
print(vectors[0])

print("\nNumber of values in first embedding:")
print(len(vectors[0]))
