import torch

from mini_gpt import MiniGPT


# -------------------------
# Same Training Text
# -------------------------

text = """
Java is a programming language.
Python is also a programming language.
Java is used for backend development.
Python is used for machine learning.
"""


# -------------------------
# Recreate Same Tokenizer
# -------------------------

text = text.lower()

words = text.split()

vocab = sorted(set(words))

word_to_id = {}

for i, word in enumerate(vocab):
    word_to_id[word] = i


id_to_word = {}

for word, token_id in word_to_id.items():
    id_to_word[token_id] = word


# -------------------------
# Same GPT Settings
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
# Load Trained Weights
# -------------------------

model.load_state_dict(
    torch.load("mini_gpt_model.pth")
)


# Put model in prediction mode
model.eval()


# -------------------------
# Give Input
# -------------------------

input_text = "java"

input_words = input_text.lower().split()


input_ids = []

for word in input_words:
    input_ids.append(word_to_id[word])


input_tensor = torch.tensor(
    [input_ids]
)


# -------------------------
# Make Prediction
# -------------------------

with torch.no_grad():

    output = model(input_tensor)

    # Get scores for last position
    next_token_scores = output[:, -1, :]

    # Get token with highest score
    predicted_id = torch.argmax(
        next_token_scores,
        dim=-1
    ).item()


# -------------------------
# Convert ID Back to Word
# -------------------------

predicted_word = id_to_word[predicted_id]


print("Input:")
print(input_text)

print("\nPredicted Next Word:")
print(predicted_word)