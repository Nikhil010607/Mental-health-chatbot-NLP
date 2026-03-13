import json
import pickle
import random

# load trained model
model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

# load dataset
with open("intents.json") as file:
    data = json.load(file)

print("Mental Health Chatbot (type 'quit' to stop)")

while True:
    user = input("You: ")

    if user.lower() == "quit":
        break

    X = vectorizer.transform([user])
    tag = model.predict(X)[0]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            response = random.choice(intent["responses"])
            print("Bot:", response)