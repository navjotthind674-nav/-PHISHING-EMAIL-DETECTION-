import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Load Dataset
# ==========================
print("Loading dataset...")

df = pd.read_csv("emails.csv")

print("\nDataset Preview:")
print(df.head())

# ==========================
# Feature Extraction
# ==========================

phishing_keywords = [
    "verify",
    "urgent",
    "password",
    "bank",
    "click",
    "login",
    "account",
    "suspended",
    "update",
    "security",
    "limited",
    "confirm"
]


def count_urls(text):
    return len(re.findall(r'http[s]?://\\S+', str(text)))


def count_keywords(text):
    text = str(text).lower()
    return sum(1 for word in phishing_keywords if word in text)


df["url_count"] = df["text"].apply(count_urls)
df["keyword_count"] = df["text"].apply(count_keywords)

print("\nFeature Extraction Complete")
print(df[["url_count", "keyword_count"]].head())

# ==========================
# Text Vectorization
# ==========================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_text = vectorizer.fit_transform(df["text"])

# Additional Features
extra_features = df[["url_count", "keyword_count"]].values

# Combine Features
X = np.hstack((X_text.toarray(), extra_features))

y = df["label"]

# ==========================
# Train/Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================

print("\nTraining Model...")

model = MultinomialNB()
model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

y_pred = model.predict(X_test)

# ==========================
# Evaluation
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================
# Test Custom Emails
# ==========================

print("\nEmail Testing Mode")
print("Type 'exit' to quit")

while True:

    email = input("\nEnter Email Text: ")

    if email.lower() == "exit":
        break

    url_count = count_urls(email)
    keyword_count = count_keywords(email)

    email_vector = vectorizer.transform([email])

    test_features = np.hstack(
        (
            email_vector.toarray(),
            [[url_count, keyword_count]]
        )
    )

    prediction = model.predict(test_features)

    print("\nPrediction:", prediction[0])

    print("URL Count:", url_count)
    print("Keyword Count:", keyword_count)