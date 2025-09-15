# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import io
from tqdm import tqdm

# NLP/Models
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Keywords & WordCloud
import yake
from wordcloud import WordCloud
import matplotlib.pyplot as plt

nltk.download('punkt', quiet=True)
nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords', quiet=True)

st.set_page_config(layout="wide", page_title="eConsultation — Comment Analyzer (Demo)")

# ---------- Helpers ----------

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.strip()

@st.cache_resource
def get_sentiment_pipeline():
    try:
        # lighter sentiment model
        return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    except Exception as e:
        # fallback to NLTK VADER
        return None

@st.cache_resource
def get_summarizer():
    try:
        return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    except Exception as e:
        return None

@st.cache_resource
def get_embedding_model():
    try:
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        return None

def sentiment_with_vader(text, sia):
    s = sia.polarity_scores(text)
    compound = s['compound']
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return label, float(abs(compound))

def extract_keywords(text, max_kw=5):
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, top=max_kw)
    keywords = kw_extractor.extract_keywords(text)
    return [k for k, score in keywords]

def generate_wordcloud(all_text):
    wc = WordCloud(width=800, height=400, background_color='white', collocations=False).generate(all_text)
    fig, ax = plt.subplots(figsize=(10,5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)

def cluster_embeddings(embeddings, n_clusters=5):
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(embeddings)
    return labels

def find_duplicates(embeddings, threshold=0.88):
    sims = cosine_similarity(embeddings)
    n = sims.shape[0]
    groups = []
    visited = set()
    for i in range(n):
        if i in visited: continue
        group = {i}
        for j in range(i+1, n):
            if sims[i,j] >= threshold:
                group.add(j)
                visited.add(j)
        visited.add(i)
        groups.append(sorted(list(group)))
    return groups

# ---------- UI ----------
st.title("📝 eConsultation Comment Analyzer — Demo")
st.markdown("Upload a CSV with columns: `id, comment` or use the sample provided below.")

# sample dataset if none uploaded
SAMPLE_CSV = """id,comment
1,The draft policy is very clear and easy to understand.
2,I completely disagree with this proposal, it will create more problems.
3,This is a good initiative, but it needs more clarity on implementation.
4,The document is too lengthy and confusing.
5,Excellent step by the government, very useful for businesses.
6,I don't think this amendment will help anyone.
7,The proposed changes are fair and logical.
8,This draft lacks proper explanation and examples.
9,Great work, this will simplify compliance.
10,Neutral comment just to test the system.
"""

uploaded = st.file_uploader("Upload comments CSV", type=['csv'])
if uploaded is None:
    if st.button("Load sample dataset"):
        df = pd.read_csv(io.StringIO(SAMPLE_CSV))
    else:
        st.stop()
else:
    df = pd.read_csv(uploaded)

# Basic cleaning
st.subheader("Preview Data")
df['comment'] = df['comment'].astype(str)
df['clean_comment'] = df['comment'].apply(clean_text)
st.dataframe(df[['id','comment']])

# Model resources
st.sidebar.header("Settings / Models")
use_hf_sentiment = st.sidebar.checkbox("Use HuggingFace sentiment model (if available)", value=True)
use_hf_summarizer = st.sidebar.checkbox("Use HuggingFace summarizer (if available)", value=True)
n_clusters = st.sidebar.number_input("Number of clusters (for theme detection)", min_value=1, max_value=10, value=3)
dup_threshold = st.sidebar.slider("Duplicate similarity threshold", min_value=0.75, max_value=0.99, value=0.88)

sent_pipeline = get_sentiment_pipeline() if use_hf_sentiment else None
summ_pipeline = get_summarizer() if use_hf_summarizer else None
embed_model = get_embedding_model()

# Sentiment & Summary
st.subheader("Sentiment & Summary")
sia = SentimentIntensityAnalyzer()

sentiments = []
scores = []
summaries = []
keywords_list = []

for txt in tqdm(df['clean_comment'].tolist(), desc="Processing"):
    # Sentiment
    if sent_pipeline is not None:
        try:
            out = sent_pipeline(txt[:512])[0]  # truncate long text
            label = out['label']
            # HF label often 'POSITIVE'/'NEGATIVE'
            label = "Positive" if 'POS' in label.upper() else ("Negative" if 'NEG' in label.upper() else "Neutral")
            score = float(out.get('score', 0.0))
        except Exception:
            label, score = sentiment_with_vader(txt, sia)
    else:
        label, score = sentiment_with_vader(txt, sia)

    # Summary
    summary = ""
    if summ_pipeline is not None:
        try:
            # for short comments summarizer may output same text; guard it
            summ_out = summ_pipeline(txt, max_length=40, min_length=8, do_sample=False)
            summary = summ_out[0]['summary_text']
        except Exception:
            # fallback to first sentence
            summary = txt.split('. ')[0][:200]
    else:
        summary = txt.split('. ')[0][:200]

    # Keywords
    kws = extract_keywords(txt, max_kw=5)

    sentiments.append(label)
    scores.append(score)
    summaries.append(summary)
    keywords_list.append(", ".join(kws))

df['sentiment'] = sentiments
df['sentiment_score'] = scores
df['summary'] = summaries
df['keywords'] = keywords_list

st.success("Processed ✅")
st.dataframe(df[['id','comment','sentiment','sentiment_score','summary','keywords']])

# Word Cloud
st.subheader("Word Cloud (All comments)")
all_text = " ".join(df['clean_comment'].tolist())
generate_wordcloud(all_text)

# Embeddings, Clustering, Duplicates
if embed_model is None:
    st.warning("Embedding model not available — duplicate detection & clustering disabled.")
else:
    with st.spinner("Computing embeddings & clusters..."):
        embeddings = embed_model.encode(df['clean_comment'].tolist(), show_progress_bar=False)
        labels = cluster_embeddings(embeddings, n_clusters=n_clusters)
        df['cluster'] = labels
        groups = find_duplicates(embeddings, threshold=dup_threshold)

    st.subheader("Clusters (theme detection)")
    for c in sorted(df['cluster'].unique()):
        st.write(f"**Cluster {c}** — count: {int((df['cluster']==c).sum())}")
        sample = df[df['cluster']==c].head(5)
        for _, row in sample.iterrows():
            st.write(f"- ({row['id']}) {row['summary']} — _{row['sentiment']} ({row['sentiment_score']:.2f})_")

    st.subheader("Potential Duplicate Groups (by similarity)")
    for group in groups:
        if len(group) <= 1:
            continue
        st.write("Group:")
        for idx in group:
            st.write(f"- ({int(df.iloc[idx]['id'])}) {df.iloc[idx]['comment']} — [{df.iloc[idx]['sentiment']}]")

# Export
st.subheader("Download Results")
to_download = df[['id','comment','clean_comment','sentiment','sentiment_score','summary','keywords','cluster']] if 'cluster' in df.columns else df[['id','comment','clean_comment','sentiment','sentiment_score','summary','keywords']]
csv = to_download.to_csv(index=False).encode('utf-8')
st.download_button("Download CSV of results", data=csv, file_name="comment_analysis_results.csv", mime='text/csv')

st.info("Note: This is a demo. For production: add PII masking, proper error handling, language detection, and access control.")
