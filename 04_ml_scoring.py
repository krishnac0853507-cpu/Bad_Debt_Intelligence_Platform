# Databricks notebook source
# MAGIC %pip install xgboost scikit-learn
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

folder = "/Volumes/workspace/gold/model_files/"
cfg = json.load(open(folder + "config.json"))
g = spark.table("workspace.gold.model_features").toPandas()
X = g[cfg["feature_names"]].astype(float)

def score(file):
    m = XGBClassifier()
    m.load_model(folder + file)
    return m.predict_proba(X)[:, 1]

main = score("main.ubj")
boot = np.array([score(f"boot_{i:02d}.ubj") for i in range(cfg["n_boot"])])
bad = main >= cfg["threshold"]

out = pd.DataFrame({
    "Customer": g["Customer"].astype(str),
    "risk_score": main.astype(float),
    "ci_low": np.percentile(boot, 2.5, axis=0),
    "ci_high": np.percentile(boot, 97.5, axis=0),
    "verdict": np.where(bad, "Bad", "Good"),
    "confidence_pct": ((boot >= cfg["threshold"]) == bad).mean(axis=0) * 100,
    "actual_target": g["TARGET"],
})
spark.createDataFrame(out).write.mode("overwrite").saveAsTable("workspace.gold.customer_scores")

print("scored:", len(out), "| flagged Bad:", int(bad.sum()))

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW workspace.gold.dashboard AS
# MAGIC SELECT s.risk_score, s.verdict, s.confidence_pct, s.actual_target,
# MAGIC        p.RESIDENTIAL, p.BUREAU_DEFAULT,
# MAGIC        COALESCE(p.EMPLOYED_STATUS, 'Missing') AS employed_status,
# MAGIC        COALESCE(p.SCORE_BAND_CR22, 'Missing') AS score_band
# MAGIC FROM workspace.gold.customer_scores s
# MAGIC JOIN workspace.silver.customer_prepared p
# MAGIC   ON CAST(s.Customer AS DOUBLE) = CAST(p.Customer AS DOUBLE);
# MAGIC
# MAGIC SELECT verdict, COUNT(*) AS customers
# MAGIC FROM workspace.gold.dashboard
# MAGIC GROUP BY verdict;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW workspace.gold.priority_list AS
# MAGIC SELECT CAST(CAST(Customer AS DOUBLE) AS BIGINT) AS customer_id,
# MAGIC        ROUND(risk_score, 3) AS risk_score,
# MAGIC        confidence_pct
# MAGIC FROM workspace.gold.customer_scores
# MAGIC WHERE verdict = 'Bad';
# MAGIC
# MAGIC SELECT COUNT(*) AS to_check FROM workspace.gold.priority_list;

# COMMAND ----------

