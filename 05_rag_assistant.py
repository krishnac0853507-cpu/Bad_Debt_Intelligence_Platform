# Databricks notebook source
# MAGIC %pip install openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from openai import OpenAI

token = WorkspaceClient().config.authenticate()["Authorization"].split()[1]
client = OpenAI(api_key=token,
    base_url="https://dbc-ff49ecec-aa5d.cloud.databricks.com/ai-gateway/mlflow/v1")

def ask_llm(prompt):
    r = client.chat.completions.create(model="system.ai.gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}])
    out = r.choices[0].message.content
    if isinstance(out, list):   # this model may also send its "thinking"; keep the answer
        out = "".join(p.get("text", "") for p in out if p.get("type") == "text")
    return out

print(ask_llm("Say hello"))

# COMMAND ----------

spark.sql("CREATE VOLUME IF NOT EXISTS workspace.gold.docs")

# COMMAND ----------

import pandas as pd

folder = "/Volumes/workspace/gold/docs/"
file = [f.name for f in dbutils.fs.ls(folder) if f.name.endswith(".xlsx")][0]

sheet = spark.read.format("excel").load(folder + file).toPandas()
docs = [" - ".join(str(v) for v in row if pd.notna(v)) for row in sheet.values]

docs += [
  "actual_target: 1 means the customer really was bad debt, 0 means not.",
  "verdict: the model's prediction. Bad when risk_score is 0.71 or more.",
  "confidence_pct: share of 20 bootstrap models that agree with the verdict.",
  "AGENCY_AMT and MTH_TILL_AGENCY were removed because they could leak the answer to the model.",
  "On past customers, 35 percent of Bad flags were right and about 36 percent of bad debts were caught.",
]
print(file, "| documents:", len(docs))

# COMMAND ----------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
doc_numbers = vec.fit_transform(docs)

def ask(question):
    scores = cosine_similarity(vec.transform([question]), doc_numbers)[0]
    pages = "\n".join(docs[i] for i in scores.argsort()[::-1][:5])   # best 5 pages
    return ask_llm(
        "Answer in simple words using ONLY these notes. "
        "If the answer is not there, say you don't know.\n\n"
        f"Notes:\n{pages}\n\nQuestion: {question}")

print(ask("What does confidence_pct mean?"))
print("---")
print(ask("Why was AGENCY_AMT removed?"))
print("---")
print(ask("What is the capital of France?"))

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from openai import OpenAI

token = WorkspaceClient().config.authenticate()["Authorization"].split()[1]
client = OpenAI(api_key=token,
    base_url="https://dbc-ff49ecec-aa5d.cloud.databricks.com/ai-gateway/mlflow/v1")

def ask_llm(prompt):
    r = client.chat.completions.create(model="system.ai.gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}])
    out = r.choices[0].message.content
    if isinstance(out, list):
        out = "".join(p.get("text", "") for p in out if p.get("type") == "text")
    return out

# COMMAND ----------

import mlflow

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/bad_debt_scoring")

r = spark.sql("""SELECT COUNT(*) AS scored,
  SUM(CASE WHEN verdict='Bad' THEN 1 ELSE 0 END) AS flagged,
  SUM(CASE WHEN verdict='Bad' AND actual_target=1 THEN 1 ELSE 0 END) AS hits,
  SUM(actual_target) AS bad FROM workspace.gold.customer_scores""").first()

folder = "/Volumes/workspace/gold/model_files/"
with mlflow.start_run(run_name="batch_scoring_v3"):
    mlflow.log_params({"model": "xgboost_v3", "threshold": 0.71, "n_boot": 20})
    mlflow.log_metrics({"scored": r.scored, "flagged": r.flagged,
                        "precision_past_data": r.hits / r.flagged,
                        "recall_past_data": r.hits / r.bad})
    mlflow.log_artifact(folder + "config.json")
    mlflow.log_artifact(folder + "main.ubj")
print("logged")

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient

path = WorkspaceClient().apps.get("hello-world").default_source_code_path

code = r'''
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
'''

open(path + "/app.py", "w").write(code)
open(path + "/requirements.txt", "w").write("openai\nscikit-learn\n")
json.dump(docs, open(path + "/notes.json", "w"))
print("app files written")

# COMMAND ----------

import pandas as pd

folder = "/Volumes/workspace/gold/docs/"
file = [f.name for f in dbutils.fs.ls(folder) if f.name.endswith(".xlsx")][0]
sheet = spark.read.format("excel").load(folder + file).toPandas()
docs = [" - ".join(str(v) for v in row if pd.notna(v)) for row in sheet.values]

docs += [
  "actual_target: 1 means the customer really was bad debt, 0 means not.",
  "verdict: the model's prediction. Bad when risk_score is 0.71 or more.",
  "confidence_pct: share of 20 bootstrap models that agree with the verdict.",
  "AGENCY_AMT and MTH_TILL_AGENCY were removed because they could leak the answer to the model.",
  "On past customers, 35 percent of Bad flags were right and about 36 percent of bad debts were caught.",
]
print("documents:", len(docs))

# COMMAND ----------

from databricks.sdk import WorkspaceClient

path = WorkspaceClient().apps.get("hello-world").default_source_code_path
open(path + "/requirements.txt", "w").write("databricks-sdk\nopenai\nscikit-learn\n")
print("updated")

# COMMAND ----------

