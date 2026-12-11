import hashlib
import re
import time

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CLEAN_FILE = "kb_clean.csv"
HASH_FILE = "kb_clean.sha256"
MIN_SCORE = 0.22          # fixed, user change nahi kar sakta
MAX_INPUT = 500
MAX_HISTORY = 30
COOLDOWN_SEC = 2

REFUSAL_TEXT = (
    "Maazrat! Yeh maloomat official record mein nahi mili. "
    "Baraye meharbani DLIMS ya qareebi licence centre se tasdeeq karein."
)
OUT_OF_SCOPE_WORDS = [
    "dubai", "uae", "canada", "usa", "america", "uk", "london",
    "saudi", "qatar", "australia", "india", "mars", "karachi", "sindh", "kpk",
]

st.set_page_config(page_title="License Sahulat", layout="centered")


def clean_input(text):
    if not text:
        return ""
    text = re.sub(r"(?is)<script.*?>.*?</script>", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return text.strip()[:MAX_INPUT]


def is_out_of_scope(query):
    q = query.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", q) for w in OUT_OF_SCOPE_WORDS)


def safe_url(url):
    u = str(url).strip()
    if re.match(r"^https?://[^\s()<>\"']+$", u):
        return u
    return "N/A"


@st.cache_resource
def load_index():
    with open(CLEAN_FILE, "rb") as f:
        raw = f.read()
    with open(HASH_FILE, "r") as f:
        expected = f.read().strip()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("KB integrity check failed")

    df = pd.read_csv(CLEAN_FILE).fillna("").astype(str)
    search_text = (df["title"] + " " + df["text"] + " " + df["language"]).str.strip()
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    mat = vec.fit_transform(search_text)
    return df, vec, mat


def find_match(query, df, vec, mat):
    if is_out_of_scope(query):
        return None, 0.0
    q_vec = vec.transform([query])
    scores = cosine_similarity(q_vec, mat).flatten()
    idx = int(scores.argmax())
    score = float(scores[idx])
    if score < MIN_SCORE:
        return None, score
    return df.iloc[idx], score


st.title("License Sahulat")
st.caption("Punjab Driving Licence Guide — Official KB Only")

try:
    df, vec, mat = load_index()
except Exception:
    st.error("Knowledge base load nahi ho saka. Pehle `python build_index.py` chalayein.")
    st.stop()

with st.sidebar:
    st.header("System Info")
    st.write(f"**Records Loaded:** `{len(df)}`")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

if "chat" not in st.session_state:
    st.session_state.chat = []

for item in st.session_state.chat:
    with st.chat_message(item["role"]):
        st.markdown(item["msg"])

prompt = st.chat_input("Apna sawal likhein...")

if prompt is not None:
    now = time.time()
    if now - st.session_state.get("last_q", 0) < COOLDOWN_SEC:
        st.warning("Thora ruk kar dobara poochein.")
        st.stop()
    st.session_state.last_q = now

    query = clean_input(prompt)
    if not query:
        st.warning("Khali sawal na bhejein (max 500 characters).")
    else:
        st.session_state.chat.append({"role": "user", "msg": query})
        with st.chat_message("user"):
            st.markdown(query)

        row, score = find_match(query, df, vec, mat)
        with st.chat_message("assistant"):
            if row is None:
                reply = REFUSAL_TEXT
            else:
                reply = (
                    f"**{row['title']}**\n\n"
                    f"{row['text']}\n\n"
                    f"Source: `{row['id']}` — {safe_url(row['source_url'])}\n\n"
                    f"Last updated: {row['last_updated'] or 'N/A'} "
                    f"(Match score: {score:.2f})"
                )
            st.markdown(reply)
        st.session_state.chat.append({"role": "assistant", "msg": reply})
        st.session_state.chat = st.session_state.chat[-MAX_HISTORY:]