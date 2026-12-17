import csv
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Build the path to the dataset file relative to this script
data_path = Path(__file__).parent / "data" / "SMSSpamCollection"

# 2. Load the tab-separated dataset using the same settings as load_data.py
df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
)

# 3. Remove exact duplicate rows (same label and message)
df_clean = df.drop_duplicates(subset=["label", "message"])

# 4. Create a TF-IDF vectorizer to convert text messages into numerical features
vectorizer = TfidfVectorizer()

# 5. Learn the vocabulary from the cleaned messages and transform them into a TF-IDF matrix
X = vectorizer.fit_transform(df_clean["message"])

# 6. Print dataset counts, matrix shape, sample feature names, and first 5 matrix rows
print("Original dataset row count:", len(df))
print("Cleaned dataset row count:", len(df_clean))
print("TF-IDF matrix shape:", X.shape)
print("\nFirst 10 feature names:")
print(vectorizer.get_feature_names_out()[:10])
print("\nFirst 5 rows of the TF-IDF matrix:")
print(X[:5].toarray())

# 7. Inspect the non-zero TF-IDF scores for the first cleaned SMS
first_message = df_clean["message"].iloc[0]
feature_names = vectorizer.get_feature_names_out()
first_row_scores = X[0].toarray().flatten()

print("\nFirst cleaned SMS message:")
print(first_message)

print("\nNon-zero TF-IDF scores for the first SMS:")
for word, score in zip(feature_names, first_row_scores):
    if score > 0:
        print(f"{word}: {score:.4f}")
