import torch
import torch.nn as nn
import torch.optim as optim

from mini_gpt import MiniGPT


# -------------------------
# Training Text
# -------------------------

text = """
Java is a programming language.
Python is also a programming language.
Java is used for backend development.
Python is used for machine learning.
"""


# -------------------------
# Tokenizer
# -------------------------

text = text.lower()

words = text.split()

vocab = sorted(set(words))

word_to_id = {}

for i, word in enumerate(vocab):
    word_to_id[word] = i


token_ids = []

for word in words:
    token_ids.append(word_to_id[word])


# -------------------------
# Convert to Tensor
# -------------------------

tokens = torch.tensor(token_ids)


# Input:
# All tokens except last
inputs = tokens[:-1]


# Target:
# All tokens except first
targets = tokens[1:]


# Add batch dimension
inputs = inputs.unsqueeze(0)
targets = targets.unsqueeze(0)


# -------------------------
# GPT Settings
# -------------------------

vocab_size = len(vocab)

embedding_dimension = 8

max_sequence_length = 30

num_heads = 2

num_layers = 2


# -------------------------
# Create Model
# -------------------------

model = MiniGPT(
    vocab_size,
    embedding_dimension,
    max_sequence_length,
    num_heads,
    num_layers
)


# -------------------------
# Loss Function
# -------------------------

loss_function = nn.CrossEntropyLoss()


# -------------------------
# Optimizer
# -------------------------

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)


# -------------------------
# Training Loop
# -------------------------

for epoch in range(100):

    # Clear old gradients
    optimizer.zero_grad()

    # MiniGPT makes predictions
    predictions = model(inputs)

    # Change shape for CrossEntropyLoss
    predictions = predictions.reshape(
        -1,
        vocab_size
    )

    targets_for_loss = targets.reshape(-1)

    # Calculate how wrong the model is
    loss = loss_function(
        predictions,
        targets_for_loss
    )

    # Calculate gradients
    loss.backward()

    # Update model weights
    optimizer.step()

    # Print training progress
    if epoch % 10 == 0:
        print(
            f"Epoch {epoch} | Loss: {loss.item():.4f}"
        )


print("\nTraining Finished!")

torch.save(
    model.state_dict(),
    "mini_gpt_model.pth"
)

print("Trained model saved as mini_gpt_model.pth")