import csv
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Step 1: Build the path to the dataset file relative to this script
data_path = Path(__file__).parent / "data" / "SMSSpamCollection"

# Step 2: Load the tab-separated dataset into a pandas DataFrame
df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
)

# Step 3: Remove exact duplicate rows based on both label and message
df_clean = df.drop_duplicates(subset=["label", "message"])

# Step 4: Separate the raw SMS messages (features X) and labels (target y)
X = df_clean["message"]
y = df_clean["label"]

# Step 5: Split the data into training (80%) and testing (20%) sets,
# keeping the same spam/ham proportion in both sets (stratify=y)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Step 6: Print dataset and split summary counts
print("Total cleaned messages:", len(df_clean))
print("Training message count:", len(X_train))
print("Testing message count:", len(X_test))

print("\nTraining set label counts:")
print(y_train.value_counts())

print("\nTesting set label counts:")
print(y_test.value_counts())

# Step 7: Create a TF-IDF vectorizer to convert SMS text into numerical features
vectorizer = TfidfVectorizer()

# Step 8: Fit the vectorizer on ONLY the training messages and transform them
X_train_tfidf = vectorizer.fit_transform(X_train)

# Step 9: Transform the testing messages using the already-fitted vectorizer
X_test_tfidf = vectorizer.transform(X_test)

# Step 10: Print TF-IDF matrix shapes and learned vocabulary details
feature_names = vectorizer.get_feature_names_out()
print("\nTraining TF-IDF matrix shape:", X_train_tfidf.shape)
print("Testing TF-IDF matrix shape:", X_test_tfidf.shape)
print("Number of features learned from training data:", len(feature_names))
print("First 10 feature names:", feature_names[:10])

# Step 11: Create and train the Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
print("\nModel training succeeded!")

# Step 12: Generate predictions on the testing messages
y_pred = model.predict(X_test_tfidf)
print("Number of testing predictions generated:", len(y_pred))

# Step 13: Print the first 10 actual labels alongside their predicted labels
print("\nFirst 10 actual vs predicted labels:")
for actual, predicted in zip(y_test.iloc[:10], y_pred[:10]):
    print(f"Actual: {actual} | Predicted: {predicted}")

# Step 14: Evaluate model performance on the testing set
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="spam")
recall = recall_score(y_test, y_pred, pos_label="spam")
f1 = f1_score(y_test, y_pred, pos_label="spam")
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

print("\nModel Evaluation Metrics:")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision (spam): {precision * 100:.2f}%")
print(f"Recall (spam): {recall * 100:.2f}%")
print(f"F1-score (spam): {f1 * 100:.2f}%")
print("\nConfusion Matrix (labels=['ham', 'spam']):")
print(cm)

# Step 15: Save the trained model and fitted vectorizer together using joblib
model_path = Path(__file__).resolve().parent / "spam_detector.pkl"
joblib.dump({"model": model, "vectorizer": vectorizer}, model_path)
print(f"\nSaved model and vectorizer to: {model_path}")
