# data_preprocessing.py
"""
Minimal preprocessing without spaCy.
- Reads twitter_training.csv (handles minor CSV issues)
- Keeps first 4 columns and renames: id, topic, sentiment, text
- Removes duplicates/missing text
- Cleans (urls, mentions, non-alpha), tokenizes, removes stopwords, lemmatizes (NLTK)
- Writes cleaned_feedback.csv with a 'cleaned_text' column
"""

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- NLTK setup (downloads happen once) ---
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# --- Load dataset ---
df = pd.read_csv("twitter_data.csv", engine="python", on_bad_lines="skip", header=None)
df = df.iloc[:, :4]            # keep first 4 columns
df.columns = ["id", "topic", "sentiment", "text"]

# --- Basic cleaning helpers ---
def basic_clean(text: str) -> str:
    if pd.isna(text):
        return ""
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+|https\S+", " ", t)       # remove URLs
    t = re.sub(r"@\w+|#\w+", " ", t)                    # remove mentions/hashtags
    t = re.sub(r"[^a-z\s]", " ", t)                     # keep letters & spaces
    t = re.sub(r"\s+", " ", t).strip()                  # normalize whitespace
    return t

def tokenize_lemmatize(text: str) -> str:
    if not text:
        return ""
    words = nltk.word_tokenize(text)                     # tokenization
    lemmas = []
    for w in words:
        if w in stop_words:
            continue
        w = w.strip()
        if not w:
            continue
        lemma = lemmatizer.lemmatize(w)                  # lemmatize
        if lemma and lemma not in stop_words:
            lemmas.append(lemma)
    return " ".join(lemmas)

# --- Run cleaning ---
df = df.dropna(subset=["text"])
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

# fast pipeline: basic clean -> tokenize+lemmatize
df["text"] = df["text"].apply(basic_clean)
df["cleaned_text"] = df["text"].apply(tokenize_lemmatize)

# --- Save result ---
df.to_csv("cleaned_feedback.csv", index=False)
print("✅ Saved cleaned_feedback.csv — rows:", len(df))
