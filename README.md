# SMS Spam Message Detector

A machine learning project and interactive Streamlit web application that classifies SMS text messages as **spam** or **legitimate (ham)** using TF-IDF text vectorization and a Multinomial Naive Bayes classifier.

## Project Overview & Objective

Unwanted SMS spam—including phishing attempts, promotional scams, and fraudulent alerts—poses both a nuisance and a security risk. The objective of this project is to build an end-to-end text classification pipeline that:

1. Loads and deduplicates labeled SMS messages.
2. Converts raw text messages into numerical feature vectors using TF-IDF.
3. Trains and evaluates a Multinomial Naive Bayes classifier on a stratified train/test split.
4. Serializes the trained model and vectorizer (`spam_detector.pkl`) for real-time inference through a Streamlit web interface (`app.py`).

## Project Structure

```text
spam-message-detector/
├── data/
│   └── SMSSpamCollection   # UCI SMS Spam Collection tab-separated dataset
├── app.py                  # Streamlit web application for SMS spam prediction
├── load_data.py            # Script to inspect dataset size, label counts, and sample rows
├── preprocess.py           # Script to test deduplication and TF-IDF feature extraction
├── train_model.py          # Script to split data, train MultinomialNB, evaluate, and save model
├── spam_detector.pkl       # Saved joblib bundle containing the trained model and vectorizer
├── .gitignore              # Git ignore rules for Python, virtual environments, and secrets
└── README.md               # Project documentation
```

## Technologies Used

- **Python** (`csv`, `pathlib`)
- **pandas** — tab-separated dataset loading and duplicate removal
- **scikit-learn** — `TfidfVectorizer`, `train_test_split`, `MultinomialNB`, and evaluation metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`)
- **joblib** — serialization and loading of the trained model and TF-IDF vectorizer
- **Streamlit** — interactive web UI for testing SMS messages in real time

## How the SMS Dataset Is Processed

1. **Loading**: `data/SMSSpamCollection` is read as a tab-separated file without a header row (`sep="\t"`, `header=None`, `names=["label", "message"]`) and with `quoting=csv.QUOTE_NONE` so quotation marks inside SMS text do not break row parsing.
2. **Deduplication**: Exact duplicate rows matching both `label` and `message` are removed using `drop_duplicates(subset=["label", "message"])`.
3. **Train/Test Split**: In `train_model.py`, the cleaned messages and labels are split into **80% training** and **20% testing** sets (`test_size=0.2`, `random_state=42`, `stratify=y`) so the `ham`/`spam` class ratio is preserved across both splits.
4. **Leakage-Free Vectorization**: `TfidfVectorizer()` is fit **only** on the training messages (`fit_transform(X_train)`). The test messages are transformed using that already-fitted vectorizer (`transform(X_test)`).

## TF-IDF Vectorization & Multinomial Naive Bayes

### TF-IDF Vectorization
`TfidfVectorizer` converts variable-length SMS text into a numerical matrix based on two components:
- **Term Frequency (TF)**: How often a word/token appears in a specific message.
- **Inverse Document Frequency (IDF)**: Downweights common words appearing across many messages and assigns higher weight to rarer, more informative terms.

### Multinomial Naive Bayes
`MultinomialNB` is a probabilistic classifier grounded in Bayes' theorem. Assuming conditional independence across token features given the class label (`ham` or `spam`), it computes the posterior probability of each class from the TF-IDF weighted feature distributions learned during training. It is well suited for high-dimensional sparse text vectors and provides fast training and inference.

After training, `train_model.py` saves both the fitted `TfidfVectorizer` and trained `MultinomialNB` model together in `spam_detector.pkl`. In `app.py`, `@st.cache_resource` loads this bundle once and transforms user-entered SMS messages on demand.

## Model Evaluation Results

Evaluated on the stratified 20% test split (`labels=["ham", "spam"]`, `pos_label="spam"`):

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **95.27%** |
| **Precision (spam)** | **100%** |
| **Recall (spam)** | **62.60%** |
| **F1-score (spam)** | **77%** |

### Confusion Matrix

Confusion matrix with `labels=["ham", "spam"]`:

```text
[[904,   0],
 [ 49,  82]]
```

| | Predicted: `ham` | Predicted: `spam` |
| :--- | :---: | :---: |
| **Actual: `ham`** | 904 (True Negatives) | 0 (False Positives) |
| **Actual: `spam`** | 49 (False Negatives) | 82 (True Positives) |

- **0 false positives**: Every legitimate (`ham`) message in the test split was classified correctly.
- **82 true positives / 49 false negatives**: Out of 131 spam messages in the test split, 82 were caught and 49 were missed.

## Installation & Running the Streamlit Website

### 1. Create and activate a virtual environment (optional, recommended)

```bash
python -m venv .venv
```

On Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn joblib streamlit
```

### 3. Run the Streamlit web application

From the `spam-message-detector` project directory:

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit in your browser, paste or type an SMS message into the text box, and click **Predict**.

### Optional: Run the data and training scripts

```bash
python load_data.py      # Inspect dataset row counts and sample messages
python preprocess.py     # Inspect deduplication and TF-IDF matrix details
python train_model.py    # Retrain the model, print metrics, and regenerate spam_detector.pkl
```

## Dataset Attribution

This project uses the **SMS Spam Collection** dataset from the **UCI Machine Learning Repository** (originally compiled by Tiago A. Almeida and José María Gómez Hidalgo), stored locally at `data/SMSSpamCollection`.

## Current Limitations

- **Missed spam messages (low recall)**: With **62.60% recall** (`49` false negatives out of `131` spam test messages), more than a third of spam messages in the test set are misclassified as `ham`. While precision is 100%, the model favors avoiding false alarms at the cost of letting many spam texts through.
- **Class imbalance**: The dataset has substantially more `ham` messages than `spam` messages, which—alongside default `MultinomialNB()` priors and smoothing—makes the classifier conservative about predicting `spam`.
- **Default text feature extraction**: `TfidfVectorizer()` currently uses default unigram settings without n-grams (bigrams/trigrams), character n-grams, custom stop-word tuning, or normalization for URLs, phone numbers, and currency symbols.
- **Obfuscated or novel spam**: Misspellings, slang, unseen vocabulary outside the training set, and newer phishing patterns can evade detection until the model is retrained with updated examples.
- **Binary output only**: The Streamlit UI displays only the final `ham`/`spam` label rather than probability or confidence scores.
