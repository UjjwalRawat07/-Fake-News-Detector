import pandas as pd
import os

print("Files in folder:", os.listdir())

try:
    df = pd.read_csv("news.csv")
except FileNotFoundError:
    print(" ERROR: news.csv file not found!")
    print(" Make sure news.csv is in the same folder as this file.")
    exit()

print("\nDataset Preview:")
print(df.head())

if 'text' not in df.columns or 'label' not in df.columns:
    print("ERROR: Dataset must have 'text' and 'label' columns")
    exit()

from sklearn.model_selection import train_test_split

X = df['text']
y = df['label']

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words='english')
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
print("\n Model Accuracy:", accuracy_score(y_test, y_pred))

def predict_news(news):
    vect = vectorizer.transform([news])
    result = model.predict(vect)[0]
    return result

print("\n Enter a news headline to check:")
user_input = input(">> ")

prediction = predict_news(user_input)

print("\n Prediction:", prediction.upper())