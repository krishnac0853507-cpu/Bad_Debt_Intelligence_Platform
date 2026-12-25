# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.gold.model_files;

# COMMAND ----------

import json
from pyspark.sql import functions as F

features = json.load(open("/Volumes/workspace/gold/model_files/config.json"))["feature_names"]

t = spark.table("workspace.silver.customer_prepared")
t = t.fillna("Missing", subset=["SCORE_INDICATOR_CR22", "SCORE_BAND_CR22", "SCORECARD_CR21",
             "DOC_TYPE", "VISA_TYPE", "EMPLOYED_STATUS", "EMPLOYED_TYPE"])

# split the two mixed columns into a number part and a letter part
for c in ["NO_STATUS_VCR183", "CD_STS_VCR184"]:
    num = F.expr(f"try_cast({c} as double)")
    t = (t.withColumn(c + "_NUM", F.coalesce(num, F.lit(-1.0)))
          .withColumn(c + "_CAT", F.when(num.isNull(), F.col(c)).otherwise("Numeric")))

# words that have a natural order become 0, 1, 2...
order = {
    "SCORE_BAND_CR22": ["Missing", "A", "B", "C", "D", "E", "F", "G", "H", "I"],
    "BUREAU_ENQUIRIES_12_MONTHS": ["queries 12 Months " + x for x in
                                   ["1-2", "3", "4-5", "6", "7", "8-11", "12-14", "14+"]],
    "BUREAU_DEFAULT": ["Default Current- Missing", "Default Current1-1000", "Default Current1000+"],
}
text_cols = [c for c, kind in t.dtypes if kind == "string" and c != "Customer" and c not in order]

cols, groups = [], {}
for name in features:
    if name in order:
        e = F.lit(-1.0)
        for i, v in enumerate(order[name]):
            e = F.when(F.col(name) == v, float(i)).otherwise(e)
    elif name in t.columns:
        e = F.col(f"`{name}`").cast("double")
    else:   # one-hot: a yes/no column
        source = max([c for c in text_cols if name.startswith(c + "_")], key=len)
        e = F.when(F.col(source) == name[len(source) + 1:], 1.0).otherwise(0.0)
        groups.setdefault(source, []).append(name)
    cols.append(e.alias(name))

(t.select("Customer", "TARGET", *cols).write.mode("overwrite")
  .option("delta.columnMapping.mode", "name").saveAsTable("workspace.gold.model_features"))

g = spark.table("workspace.gold.model_features")
print("rows:", g.count(), "| columns:", len(g.columns))
for c in order:
    print(c, "unknown:", g.filter(F.col(c) == -1).count())
for source, names in groups.items():
    total = sum(F.col(f"`{n}`") for n in names)
    print(source, "no match:", g.filter(total == 0).count())

# COMMAND ----------

import json
import numpy as np
import pandas as pd

folder = "/Volumes/workspace/gold/model_files/"
features = json.load(open(folder + "config.json"))["feature_names"]

old = pd.read_csv(folder + "features.csv.gz",
                  index_col="customer_id", dtype={"customer_id": str})
new = spark.table("workspace.gold.model_features").toPandas()
new["Customer"] = new["Customer"].astype(str).str.replace(r"\.0$", "", regex=True)
new = new.set_index("Customer")

ids = old.index.intersection(new.index)
same = np.isclose(old.loc[ids, features].astype(float),
                  new.loc[ids, features].astype(float), equal_nan=True)
wrong = pd.Series((~same).sum(axis=0), index=features)

print("old rows:", len(old), "| matched customers:", len(ids))
print("columns that differ:", (wrong > 0).sum())
print(wrong[wrong > 0].to_string())

# COMMAND ----------

a = old.loc[ids, features].astype(float)
b = new.loc[ids, features].astype(float)

for c in wrong[wrong > 0].index:
    bad = ~np.isclose(a[c], b[c], equal_nan=True)
    blank = bad & b[c].isna().to_numpy()
    fills = a.loc[blank, c].unique()
    value = fills[0] if len(fills) == 1 and blank.sum() >= 5 else "-"
    print(c, "| differ:", bad.sum(), "| blank in new:", blank.sum(),
          "| different fill values:", len(fills), "| fill:", value)

# COMMAND ----------

fills = {c: float(a[c][b[c].isna()].iloc[0]) for c in wrong[wrong > 0].index}
json.dump(fills, open(folder + "fill_values.json", "w"))

g = spark.table("workspace.gold.model_features").fillna(fills)
(g.write.mode("overwrite").option("delta.columnMapping.mode", "name")
  .saveAsTable("workspace.gold.model_features"))

new2 = spark.table("workspace.gold.model_features").toPandas()
new2["Customer"] = new2["Customer"].astype(str).str.replace(r"\.0$", "", regex=True)
c2 = new2.set_index("Customer").loc[ids, features].astype(float)

print("rows:", len(new2))
print("columns that differ:", int((~np.isclose(a, c2, equal_nan=True)).any(axis=0).sum()))
print("blanks left in all rows:", int(new2[features].isna().sum().sum()))

# COMMAND ----------

