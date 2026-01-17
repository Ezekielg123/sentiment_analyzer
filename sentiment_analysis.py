import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = {
    "text": [
        "I love this product",
        "This product is amazing",
        "Absolutely fantastic experience",
        "Very happy with the purchase",
        "Excellent quality and service",
        "I am satisfied with this item",
        "Really loved it",
        "Highly recommend this product",
        "Superb quality and performance",
        "Best purchase ever",
        "This is a bad product",
        "Worst product I have ever bought",
        "Very disappointing experience",
        "I hate this item",
        "Not good at all",
        "Terrible quality",
        "Completely useless product",
        "I am unhappy with this purchase",
        "Waste of money",
        "Awful experience overall"
    ],
    "sentiment": [
        1,1,1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0,0,0
    ]
}

df = pd.DataFrame(data)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

df["clean_text"] = df["text"].apply(clean_text)

x_train, x_test, y_train, y_test = train_test_split(
    df["clean_text"], df["sentiment"], test_size=0.3, random_state=42, stratify=df["sentiment"]
)

vectorizer = TfidfVectorizer(ngram_range=(1,2))
x_train_vec = vectorizer.fit_transform(x_train)
x_test_vec = vectorizer.transform(x_test)

model = MultinomialNB()
model.fit(x_train_vec, y_train)

y_pred = model.predict(x_test_vec)
print("accuracy:", accuracy_score(y_test, y_pred))

def predict_sentiment(text):
    vector = vectorizer.transform([clean_text(text)])
    return "Positive" if model.predict(vector)[0] == 1 else "Negative"

print(predict_sentiment("I really love this product"))
print(predict_sentiment("This is very bad"))
print(predict_sentiment("Worst experience ever"))
print(predict_sentiment("Excellent quality and service"))
