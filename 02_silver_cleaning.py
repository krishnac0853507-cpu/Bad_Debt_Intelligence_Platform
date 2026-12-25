# Databricks notebook source
main = spark.table("workspace.bronze.main_data")
extra = spark.table("workspace.bronze.additional_info")

extra = extra.drop("AGENCY_AMT", "MTH_TILL_AGENCY").dropDuplicates()

main = main.withColumnRenamed("CD_STS_RESIDENTIAL", "CD_STS_RESIDENTIAL_x")
extra = extra.withColumnRenamed("CD_STS_RESIDENTIAL", "CD_STS_RESIDENTIAL_y")

joined = main.join(extra, on="Customer", how="left")
assert joined.count() == main.count(), "Join added rows, stop here"

(joined.write.mode("overwrite")
    .option("delta.columnMapping.mode", "name")
    .saveAsTable("workspace.silver.customer_joined"))

t = spark.table("workspace.silver.customer_joined")
print("rows:", t.count(), "| columns:", len(t.columns))

# COMMAND ----------

from pyspark.sql import functions as F

t = spark.table("workspace.silver.customer_joined")
empty = t.select([F.sum(F.col(f"`{c}`").isNull().cast("int")).alias(c)
                  for c in t.columns]).first()

print("TEXT columns:", [c for c, kind in t.dtypes if kind == "string"])
print("\nColumns with empty values:")
for c in t.columns:
    if empty[c] > 0:
        print(c, "->", empty[c])

# COMMAND ----------

from pyspark.sql import functions as F

t = spark.table("workspace.silver.customer_joined")

t = (t.drop("CD_STS_RESIDENTIAL_y")
      .withColumnRenamed("CD_STS_RESIDENTIAL_x", "CD_STS_RESIDENTIAL")
      .filter(~F.col("OUTCOME").eqNullSafe("Rejected - Policy Decline"))
      .withColumn("TARGET", F.when(F.col("OUTCOME") == "Bad", 1).otherwise(0))
      .drop("OUTCOME"))

(t.write.mode("overwrite")
   .option("delta.columnMapping.mode", "name")
   .saveAsTable("workspace.silver.customer_clean"))

clean = spark.table("workspace.silver.customer_clean")
print("rows:", clean.count(), "| columns:", len(clean.columns))
clean.groupBy("TARGET").count().show()

# COMMAND ----------

from pyspark.sql import functions as F

t = spark.table("workspace.silver.customer_clean")
t = t.drop("NO_MONTHS_VCR228", "NO_SUM_VCR053", "NO_MONTHS_VCR258")

# 1) remember which values were blank (must happen BEFORE the fixes below)
flags = {"FLAG_EMPLOYED_BLANK": "EMPLOYED_NO_MTHS", "FLAG_SCORE_CR22_BLANK": "SCORE_CR22",
         "FLAG_ADDRESS_BLANK": "NO_ADDRESS_AT_MONTHS", "FLAG_CR21_BLANK": "RISK_RELATIVE_CR21",
         "FLAG_BUREAU_BLANK": "NO_MONTHS_OLDEST_ACCOUNT"}
for flag, c in flags.items():
    t = t.withColumn(flag, F.col(c).isNull().cast("int"))

# 2) -999 and negative months become blank
for c in ["NO_SCORE", "NO_SCORE_CR21", "RISK_RELATIVE_CR21"]:
    t = t.withColumn(c, F.when(F.col(c) == -999, None).otherwise(F.col(c)))
for c in ["NO_MONTHS_OLDEST_ACCOUNT", "EMPLOYED_NO_MTHS"]:
    t = t.withColumn(c, F.when(F.col(c) < 0, None).otherwise(F.col(c)))
t = t.drop("CREDIT_CARD_AMT_CR21")

# 3) pull the range (like 1-3 or 10+) out of the enquiries text
rng = F.regexp_extract("BUREAU_ENQUIRIES_12_MONTHS", r"(\d+(?:-\d+|\+)?)\s*$", 1)
t = t.withColumn("ENQ_12M_RANGE", F.when(rng != "", rng))
t = t.withColumn("ENQ_12M_LOW", F.regexp_extract("ENQ_12M_RANGE", r"^(\d+)", 1).cast("double"))

(t.write.mode("overwrite").option("delta.columnMapping.mode", "name")
   .saveAsTable("workspace.silver.customer_prepared"))

p = spark.table("workspace.silver.customer_prepared")
print("rows:", p.count(), "| columns:", len(p.columns))
print("ENQ blanks:", p.filter(F.col("ENQ_12M_LOW").isNull()).count())

# COMMAND ----------

