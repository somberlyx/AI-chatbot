# AI-chatbot

A lightweight intent-classification chatbot built with PyTorch, using a simple bag-of-words (BoW) encoder over lemmatized tokens. It loads training examples from intents.json, trains a small feed-forward network, and replies with a random response for the predicted intent.

Features
- JSON-driven training data (intents.json)
- BoW + Lemmatization with NLTK
- Compact MLP classifier (PyTorch)
- Pluggable actions via function_mappings (e.g., stocks)
- REPL loop for interactive chatting
- Model persistence (.pth + dimensions JSON)

Requirements
- Python 3.9+ (3.10/3.11 also fine)
- PyTorch
- NumPy
- NLTK

How It Works (TL;DR)
- Parse intents: tokenize + lemmatize all patterns, build a sorted unique vocabulary.
- BoW encoding: each pattern becomes a fixed-length binary vector of size |V|.
- Train: feed vectors to a 3-layer MLP with dropout; optimize CrossEntropy.
- Infer: for a user message, encode to BoW, predict intent, optionally call a function, and return a random response for that intent.


Overview of Classes
- ChatbotModel(nn.Module)
-- A small MLP:
-- Linear(input_size → 128) → ReLU → Dropout(0.5)
-- Linear(128 → 64) → ReLU → Dropout(0.5)
-- Linear(64 → num_intents) → logits

- ChatbotAssistant
-- Key methods:
--- parse_intents(): builds self.vocabulary, self.word2idx, self.documents, self.intents, and self.intents_responses
--- bag_of_words(tokens): fixed-length binary vector of size |V|
--- prepare_data(): stacks BoW features into self.X and labels into self.y
--- train_model(batch_size, lr, epochs): trains MLP with Adam + CrossEntropy
--- save_model(model_path, dimensions_path): saves weights + metadata
--- load_model(model_path, dimensions_path): restores model + vocabulary
--- process_message(input_message): predicts intent, optionally calls a function, returns a response
