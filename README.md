# Bad Debt Intelligence Platform

An end-to-end Data, ML and AI project on Databricks Free Edition. It helps a business see which customers are at risk of not paying.

## The problem

Some customers do not pay their bills. This project scores customers for that risk, so staff know which ones to check first.

## How it works

Raw Excel files → Bronze → Silver → Gold → ML scoring → Power BI and chat assistants

| Step | What happens | File |
|---|---|---|
| Bronze | Raw data saved as Delta tables | `01_bronze_ingestion.py` |
| Silver | Duplicates removed, files joined, data cleaned | `02_silver_cleaning.py` |
| Gold | 147 model features built in PySpark | `03_gold_features.py` |
| Scoring | XGBoost model from my earlier project, with 20 bootstrap models; run logged in MLflow | `04_ml_scoring.py` |
| Assistant | RAG (Retrieval-Augmented Generation): TF-IDF retrieval plus an LLM (gpt-oss-120b) over column notes | `05_rag_assistant.py` |
| App | The assistant as a Streamlit app on Databricks Apps | `app.py` |

Also built inside the tools: a Power BI dashboard, a Genie agent for questions in plain English, and a priority list of flagged customers.

## Results

- 91,822 customers scored, of which 8.15% were actual bad debt
- 7,648 flagged as risky (threshold 0.71)
- Precision 35.1% and recall 35.9% on past data

These two figures are likely optimistic, because the model learned from many of the same customers.

## A problem I found and fixed

My rebuilt features differed from the original ones in 52 columns, with no error message. The cause was that the earlier project filled blank values with fixed numbers. After applying the same filling, all columns matched for 1,000 reference customers.

## Orchestration

Notebooks 01 to 04 run in order as one Databricks Job (bronze → silver → gold → scoring), started on demand.

## Data privacy

Customer data and model files are kept in a private Databricks workspace, not in this repository. The app runs on Databricks Apps and needs a Databricks sign-in.
