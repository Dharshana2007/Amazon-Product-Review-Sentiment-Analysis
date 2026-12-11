import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("amazon_reviews.csv")

# Display dataset
print("Amazon Product Reviews")
print(data)

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Display sentiment counts
print("\nSentiment Distribution:")
print(data["sentiment"].value_counts())

import re

# Function to clean review text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Apply text cleaning
data["cleaned_review"] = data["review"].apply(clean_text)

print("\nCleaned Reviews:")
print(data[["review", "cleaned_review"]])

from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data["cleaned_review"])

# Target variable
y = data["sentiment"]

print("\nTF-IDF Feature Matrix:")
print(X.toarray())

print("\nFeature Names:")
print(vectorizer.get_feature_names_out())

from sklearn.model_selection import train_test_split

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data size:", X_train.shape[0])
print("Testing data size:", X_test.shape[0])

from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

from sklearn.metrics import accuracy_score, f1_score, classification_report

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Calculate F1-score
f1 = f1_score(y_test, y_pred, pos_label="positive")

print("\nModel Evaluation")
print("Accuracy:", accuracy)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Test new reviews
new_reviews = [
    "This product is excellent and amazing",
    "Very poor quality and disappointing"
]

# Clean new reviews
cleaned_new_reviews = [clean_text(review) for review in new_reviews]

# Convert into TF-IDF features
new_features = vectorizer.transform(cleaned_new_reviews)

# Predict sentiment
predictions = model.predict(new_features)

print("\nNew Review Predictions:")

for review, prediction in zip(new_reviews, predictions):
    print("Review:", review)
    print("Predicted Sentiment:", prediction)
    print()
