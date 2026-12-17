import csv
from pathlib import Path
import pandas as pd

# Build the path to the dataset file relative to this script
data_path = Path(__file__).parent / "data" / "SMSSpamCollection"

# Load the tab-separated dataset into a pandas DataFrame
df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
)

# Count how many ham and spam messages are in the dataset
label_counts = df["label"].value_counts()

print("Total messages:", len(df))
print("\nMessage counts by label:")
print(label_counts)

# Display the first 5 messages
print("\nFirst 5 messages:")
print(df.head(5))
