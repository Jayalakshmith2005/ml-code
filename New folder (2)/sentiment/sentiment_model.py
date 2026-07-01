import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression

# load dataset
df = pd.read_csv("sentiment_dataset.csv")

# convert text → numbers
vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
X = vectorizer.fit_transform(df["message"])

# convert labels
y = df["label"].map({"positive": 1, "negative": 0})

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# train model
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# cross validation (better accuracy)
scores = cross_val_score(model, X, y, cv=5)

print("Cross Validation Accuracy:", scores)
print("Average Accuracy:", scores.mean() * 100, "%")

# show actual test labels
print("Actual:", list(y_test))

# =========================
# TEST DIFFERENT MESSAGES
# =========================

test_messages = [
    "I hate this movie",
    "This movie is amazing",
    "Worst film ever",
    "I really enjoyed this movie"
]

for msg in test_messages:
    msg_vector = vectorizer.transform([msg])
    prediction = model.predict(msg_vector)

    if prediction[0] == 1:
        print(f"{msg} → Positive 😊")
    else:
        print(f"{msg} → Negative 😠")