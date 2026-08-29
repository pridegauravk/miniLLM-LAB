text = """
Java is a programming language.
Python is also a programming language.
Java is used for backend development.
Python is used for machine learning.
"""


# Convert text to lowercase
text = text.lower()


# Split text into words
words = text.split()

print("Words:")
print(words)


# Create vocabulary
vocab = sorted(set(words))

print("\nVocabulary:")
print(vocab)


# Create Word → ID mapping
word_to_id = {}

for i, word in enumerate(vocab):
    word_to_id[word] = i


print("\nWord to ID:")
print(word_to_id)


# Convert words into token IDs
token_ids = []

for word in words:
    token_ids.append(word_to_id[word])


print("\nToken IDs:")
print(token_ids)


# Create ID → Word mapping
id_to_word = {}

for word, token_id in word_to_id.items():
    id_to_word[token_id] = word


print("\nID to Word:")
print(id_to_word)