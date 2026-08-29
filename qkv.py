import torch
import torch.nn as nn

vocab_size = 10
embedding_dimension = 4
sequence_length = 4

token_embedding = nn.Embedding(vocab_size, embedding_dimension)
position_embedding = nn.Embedding(sequence_length, embedding_dimension)

token_ids = torch.tensor([1, 4, 7, 2])
positions = torch.arange(sequence_length)

token_vectors = token_embedding(token_ids)
position_vectors = position_embedding(positions)
X = token_vectors + position_vectors

Wq = nn.Linear(embedding_dimension, embedding_dimension)
Wk = nn.Linear(embedding_dimension, embedding_dimension)
Wv = nn.Linear(embedding_dimension, embedding_dimension)

Q = Wq(X)
K = Wk(X)
V = Wv(X)

scores = Q @ K.T
d_k = K.shape[-1]
scaled_scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

mask = torch.tril(torch.ones(sequence_length, sequence_length))
masked_scores = scaled_scores.masked_fill(mask == 0, float("-inf"))

attention_weights = torch.softmax(masked_scores, dim=-1)
attention_output = attention_weights @ V

print("Causal Mask:")
print(mask)
print("\nMasked Scores:")
print(masked_scores)
print("\nAttention Weights:")
print(attention_weights)
print("\nAttention Output:")
print(attention_output)
print("\nShapes:")
print("X:", X.shape)
print("Q:", Q.shape)
print("K:", K.shape)
print("V:", V.shape)
print("Scores:", scores.shape)
print("Attention Weights:", attention_weights.shape)
print("Attention Output:", attention_output.shape)
