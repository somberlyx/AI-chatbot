#AI Chatbot Model Implementation

import os
import json
import random

import nltk
import numpy as np 

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

nltk.download('punkt_tab')

class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

class ChatbotAssisstant:

    def __init__(self, intents_path, function_mappings = None):
        self.model = None
        self.intents_path = intents_path

        self.documents = [] #needed to turn our example sentences into numbers
        self.vocabulary = [] #needed to turn our example sentences into numbers
        self.intents = [] #Assign probabilities for each possible answer
        self.intents_responses = [] #list of choices for the outputs

        self.function_mappings = function_mappings

        self.X = None #Matrix
        self.y = None #Vectors

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()

        words = nltk.word_tokenize(text)
        words = [lemmatizer.lemmatize(word.lower()) for word in words]

        return words

chatbot = ChatbotAssisstant('intents.json')
chatbot.tokenize_and_lemmatize('Hello world, How are you? I am programming in Python today')

