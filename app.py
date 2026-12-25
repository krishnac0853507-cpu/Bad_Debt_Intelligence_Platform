
import json
import streamlit as st
from databricks.sdk import WorkspaceClient
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = json.load(open("notes.json"))
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
matrix = vec.fit_transform(docs)
cfg = WorkspaceClient().config

st.title("Bad Debt Assistant")
question = st.text_input("Ask about the columns or the model")

if question:
    scores = cosine_similarity(vec.transform([question]), matrix)[0]
    pages = "\n".join(docs[i] for i in scores.argsort()[::-1][:5])
    token = cfg.authenticate()["Authorization"].split()[1]
    client = OpenAI(api_key=token, base_url=cfg.host.rstrip("/") + "/ai-gateway/mlflow/v1")
    r = client.chat.completions.create(model="system.ai.gpt-oss-120b", messages=[{"role": "user",
        "content": "Answer simply using ONLY these notes. If not there, say you don't know.\n\n"
                   + pages + "\n\nQuestion: " + question}])
    out = r.choices[0].message.content
    if isinstance(out, list):
        out = "".join(p.get("text", "") for p in out if p.get("type") == "text")
    st.write(out)
