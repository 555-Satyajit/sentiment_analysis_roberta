# streamlit_app.py — defensive, shows errors in UI
import streamlit as st
import pandas as pd
import os
import io
import numpy as np
import altair as alt
from datetime import datetime

st.set_page_config(layout="wide", page_title="Feedback Sentiment Explorer (debuggable)")

# Quick heartbeat so we know Streamlit started
st.write("✅ Streamlit loaded successfully — debugging-enabled app")

# Utilities
def load_csv(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        uploaded_file.seek(0)
        try:
            df = pd.read_csv(uploaded_file, engine="python", on_bad_lines="skip")
        except Exception as e2:
            raise RuntimeError(f"Failed to read CSV: {e} | fallback error: {e2}")
    return df

def ensure_date(df, date_col_candidates=["date", "Date", "timestamp", "created_at"]):
    for c in date_col_candidates:
        if c in df.columns:
            try:
                df["date_parsed"] = pd.to_datetime(df[c], errors="coerce")
                return df
            except Exception:
                continue
    # synthesize a date if none present
    df = df.reset_index().rename(columns={"index": "synth_index"})
    df["date_parsed"] = pd.to_datetime(df["synth_index"], unit="D", origin=pd.Timestamp("2025-01-01"))
    return df

def has_sentiment_probs(df):
    return all(col in df.columns for col in ["positive", "negative", "neutral"])

def simple_summarize(texts, max_sentences=3):
    from collections import Counter
    import re
    joined = " ".join(map(str, texts))
    sentences = re.split(r'(?<=[.!?])\s+', joined)
    if not sentences:
        return ""
    words = re.findall(r"\w+", joined.lower())
    freq = Counter(words)
    def score(s):
        return sum(freq[w.lower()] for w in re.findall(r"\w+", s))
    scored = sorted(sentences, key=score, reverse=True)
    return " ".join(scored[:max_sentences])

# Lazy imports / functions to avoid heavy work at module import time
def try_local_model_predict(texts, model_path="sentiment_model.pkl"):
    try:
        import joblib
    except Exception as e:
        st.warning("joblib not installed; skipping local model. Install joblib if you want to use sentiment_model.pkl.")
        return None
    if not os.path.exists(model_path):
        return None
    try:
        m = joblib.load(model_path)
    except Exception as e:
        st.error(f"Failed to load local model '{model_path}': {e}")
        return None
    if hasattr(m, "predict_proba"):
        try:
            probs = m.predict_proba(texts)
        except Exception as e:
            st.error(f"predict_proba failed on local model: {e}")
            return None
        # Normalize best-effort mapping
        if probs.shape[1] == 3:
            # assume [neg, neu, pos]
            pos = probs[:,2]
            neg = probs[:,0]
            neu = probs[:,1]
        elif probs.shape[1] == 2:
            pos = probs[:,1]
            neg = probs[:,0]
            neu = np.zeros_like(pos)
        else:
            st.error(f"Unexpected predict_proba shape: {probs.shape}")
            return None
        return np.column_stack([pos, neg, neu])
    else:
        st.warning("Local model does not implement predict_proba; skipping.")
        return None

def hf_sentiment_probs_safe(texts, batch_size=32):
    # lazy import to avoid blocking at top-level
    try:
        from transformers import pipeline
    except Exception as e:
        st.warning(f"transformers not installed or import failed: {e}")
        return None
    try:
        classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment", return_all_scores=True)
    except Exception as e:
        st.warning(f"HuggingFace pipeline initialization failed: {e}")
        return None
    probs = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            out = classifier(batch)
            for item in out:
                mapping = {d["label"].lower(): d["score"] for d in item}
                pos = mapping.get("positive", 0.0)
                neg = mapping.get("negative", 0.0)
                neu = mapping.get("neutral", 0.0)
                probs.append([pos, neg, neu])
    except Exception as e:
        st.warning(f"HuggingFace inference failed: {e}")
        return None
    arr = np.array(probs)
    if arr.shape[0] != len(texts):
        return None
    return arr

# UI layout
col1, col2 = st.columns([2,1])
with col1:
    uploaded_file = st.file_uploader("Upload CSV (must contain 'text' column). Optional: 'date' or sentiment columns")
    demo_btn = st.button("Use demo sample data")
with col2:
    st.markdown("**Options**")
    use_local = st.checkbox("Try local model (sentiment_model.pkl)", value=True)
    allow_hf = st.checkbox("Allow HuggingFace (may download models)", value=False)
    n_summary = st.slider("Summary sentences", 1, 5, 3)

# Load or fallback data (never stop silently)
df = None
try:
    if uploaded_file is not None:
        df = load_csv(uploaded_file)
        st.success("Uploaded CSV loaded.")
    elif demo_btn:
        df = pd.DataFrame({
            "date": pd.date_range(end=pd.Timestamp.today(), periods=10).astype(str),
            "text": [
                "Great service and fast delivery",
                "Very disappointed with the product quality",
                "Okay experience, nothing special",
                "Excellent support team, resolved my issue",
                "Terrible packaging, box broken on arrival",
                "Loved the new features, very intuitive",
                "Not satisfied with the battery life",
                "Average, expected more",
                "Fantastic! Highly recommended",
                "Product stopped working after a week"
            ]
        })
        st.info("Loaded demo sample data.")
    else:
        if os.path.exists("cleaned_feedback.csv"):
            try:
                df = pd.read_csv("cleaned_feedback.csv")
                st.info("Loaded cleaned_feedback.csv from project root.")
            except Exception as e:
                st.warning(f"Could not read cleaned_feedback.csv: {e}")
        elif os.path.exists("feedback_with_roberta_sentiment.csv"):
            try:
                df = pd.read_csv("feedback_with_roberta_sentiment.csv")
                st.info("Loaded feedback_with_roberta_sentiment.csv from project root.")
            except Exception as e:
                st.warning(f"Could not read feedback_with_roberta_sentiment.csv: {e}")
# If still no df, provide a fallback small sample so UI is never blank
except Exception as e:
    st.exception(e)

if df is None:
    st.warning("No uploaded file and no sample found — using small fallback dataset so UI shows content.")
    df = pd.DataFrame({
        "date": pd.date_range(end=pd.Timestamp.today(), periods=5).astype(str),
        "text": ["Good product", "Bad service", "Okay", "Excellent!", "Terrible experience"]
    })

# locate text column
text_candidates = [c for c in df.columns if "text" in c.lower()] or [c for c in df.columns if c.lower().startswith("comment")]
if not text_candidates:
    st.error("No text column detected in the dataset. Please ensure your CSV contains a 'text' column.")
else:
    text_col = text_candidates[0]
    df = df.rename(columns={text_col: "text"})
    df["text"] = df["text"].astype(str)

# ensure date column exists
df = ensure_date(df)

# show sample rows but catch display errors
st.subheader("Data sample")
try:
    st.dataframe(df.head(50))
except Exception as e:
    st.error(f"Failed to render dataframe: {e}")

# Sentiment: use existing columns or compute safely
try:
    if has_sentiment_probs(df):
        st.success("Found existing sentiment columns: positive, negative, neutral.")
    else:
        st.info("No sentiment columns found. Attempting to compute probabilities.")
        sentiment_probs = None
        # try local model
        if use_local:
            sentiment_probs = try_local_model_predict(df["text"].tolist(), model_path="sentiment_model.pkl")
            if sentiment_probs is not None:
                st.success("Predictions from local model applied.")
        # try HF
        if sentiment_probs is None and allow_hf:
            sentiment_probs = hf_sentiment_probs_safe(df["text"].tolist())
            if sentiment_probs is not None:
                st.success("Predictions from HuggingFace pipeline applied.")
        # fallback heuristic if still None
        if sentiment_probs is None:
            st.warning("Using simple keyword-based fallback sentiment (weak but fast).")
            pos_kw = {"great","excellent","love","loved","fantastic","good","awesome","helpful","recommend"}
            neg_kw = {"bad","terrible","disappoint","poor","worst","not","refund","broken","hate","problem","issue"}
            probs = []
            for t in df["text"].str.lower():
                p = sum(1 for w in pos_kw if w in t)
                n = sum(1 for w in neg_kw if w in t)
                if p + n == 0:
                    probs.append([0.05, 0.05, 0.9])  # neutral heavy
                else:
                    total = p + n
                    probs.append([p/total, n/total, 0.0])
            sentiment_probs = np.array(probs)
        # attach
        df["positive"] = sentiment_probs[:,0]
        df["negative"] = sentiment_probs[:,1]
        df["neutral"] = sentiment_probs[:,2]
except Exception as e:
    st.exception(e)

# show sentiment table
st.subheader("Sentiment scores (sample)")
try:
    st.dataframe(df[["date_parsed","text","positive","negative","neutral"]].head(50))
except Exception as e:
    st.error(f"Failed to show sentiment columns: {e}")

# Visuals
st.subheader("Visual insights")

try:
    sentiment_label = df[["positive","negative","neutral"]].idxmax(axis=1)
    dist = sentiment_label.value_counts().rename_axis("sentiment").reset_index(name="count")
    c = alt.Chart(dist).mark_bar().encode(
        x=alt.X("sentiment:N"),
        y=alt.Y("count:Q"),
        tooltip=["sentiment","count"]
    ).properties(width=300, height=200)
    st.altair_chart(c, width='stretch')
except Exception as e:
    st.error(f"Failed to render distribution chart: {e}")

try:
    ts = df.groupby(df["date_parsed"].dt.date)[["positive","negative","neutral"]].mean().reset_index().rename(columns={"date_parsed":"date"})
    if not ts.empty:
        ts_melt = ts.melt(id_vars=["date"], value_vars=["positive","negative","neutral"], var_name="sent", value_name="score")
        line = alt.Chart(ts_melt).mark_line(point=True).encode(
            x=alt.X("date:T"),
            y=alt.Y("score:Q"),
            color="sent:N",
            tooltip=["date","sent","score"]
        ).properties(width=700, height=300)
        st.altair_chart(line, width='stretch')
    else:
        st.info("Not enough date info to plot time series.")
except Exception as e:
    st.error(f"Failed to render time series: {e}")

# top words
st.subheader("Top words")
try:
    from collections import Counter
    import re
    words = Counter(re.findall(r"\w+", " ".join(df["text"].astype(str)).lower()))
    top = pd.DataFrame(words.most_common(30), columns=["word","count"])
    st.dataframe(top)
except Exception as e:
    st.error(f"Top words failed: {e}")

# summarization button
st.subheader("Summaries")
if st.button("Generate summary"):
    try:
        summary = simple_summarize(df["text"].astype(str).tolist(), max_sentences=n_summary)
        st.markdown("**Summary (extractive fallback):**")
        st.write(summary)
    except Exception as e:
        st.error(f"Summarization failed: {e}")

# allow download
try:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    st.download_button("Download processed CSV", buf.getvalue(), file_name="processed_feedback.csv", mime="text/csv")
except Exception as e:
    st.error(f"Failed to create download: {e}")

st.caption("This version logs exceptions into the UI to avoid blank screens. Remove debug messaging for production.")
