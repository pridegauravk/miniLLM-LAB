import torch
import torch.nn as nn

vocab_size = 10
embedding_dimension = 128
sequence_length = 4

token_embedding = nn.Embedding(vocab_size, embedding_dimension)
position_embedding = nn.Embedding(sequence_length, embedding_dimension)

token_ids = torch.tensor([1, 4, 7, 2])
positions = torch.arange(sequence_length)

token_vectors = token_embedding(token_ids)
position_vectors = position_embedding(positions)

final_vectors = token_vectors + position_vectors

print("Token embedding shape:")
print(token_vectors.shape)

print("Position embedding shape:")
print(position_vectors.shape)

print("Final Transformer input shape:")
print(final_vectors.shape)
