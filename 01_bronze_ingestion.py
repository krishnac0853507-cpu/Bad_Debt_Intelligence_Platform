# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.bronze;
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.silver;
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.gold;
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.bronze.raw_files;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.bronze;
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.silver;
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.gold;
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.bronze.raw_files;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW VOLUMES IN workspace.bronze;

# COMMAND ----------

folder = "/Volumes/workspace/bronze/raw_files/"

for f in dbutils.fs.ls(folder):
    sheets = (spark.read.format("excel")
              .option("operation", "listSheets")
              .load(f.path))
    print(f.name, "->", [row.sheetName for row in sheets.collect()])

# COMMAND ----------

folder = "/Volumes/workspace/bronze/raw_files/"
to_check = [("Data.xlsm", "DataV2"),
            ("Data.xlsm", "Binned"),
            ("Additional_Info.xlsx", None)]   # None = first sheet

for file, sheet in to_check:
    reader = spark.read.format("excel").option("headerRows", 1)
    if sheet:
        reader = reader.option("dataAddress", sheet)
    df = reader.load(folder + file)
    print(file, sheet, "-> rows:", df.count(), "| columns:", len(df.columns))

# COMMAND ----------

folder = "/Volumes/workspace/bronze/raw_files/"
reader = spark.read.format("excel").option("headerRows", 1)

main = reader.option("dataAddress", "DataV2").load(folder + "Data.xlsm")
extra = spark.read.format("excel").option("headerRows", 1).load(folder + "Additional_Info.xlsx")

print(sorted(set(main.columns) & set(extra.columns)))

# COMMAND ----------

for name, df in [("main", main), ("extra", extra)]:
    total = df.count()
    empty = df.filter(df["Customer"].isNull()).count()
    unique = df.select("Customer").dropna().distinct().count()
    print(name, "| rows:", total, "| empty:", empty,
          "| repeated:", total - empty - unique)

# COMMAND ----------

exact = extra.dropDuplicates()
print("exact photocopy rows:", extra.count() - exact.count())
print("repeats left after removing them:",
      exact.count() - exact.select("Customer").distinct().count())

joined = main.join(extra.select("Customer"), on="Customer", how="left")
print("rows after left join:", joined.count(), "| should be:", main.count())


# COMMAND ----------

pdf = extra.toPandas().drop_duplicates()
dups = pdf[pdf.duplicated("Customer", keep=False)]

different = (dups.groupby("Customer").nunique(dropna=False) > 1).sum()

main_ids = main.select("Customer").toPandas()["Customer"]
print("customers with different rows:", dups["Customer"].nunique())
print("of these, in main:", main_ids.isin(dups["Customer"]).sum())
print(different[different > 0].sort_values(ascending=False).to_string())

# COMMAND ----------

for df, name in [(main, "main_data"), (extra, "additional_info")]:
    (df.write.mode("overwrite")
       .option("delta.columnMapping.mode", "name")   # allows spaces in column names
       .saveAsTable(f"workspace.bronze.{name}"))
    print(name, spark.table(f"workspace.bronze.{name}").count())

# COMMAND ----------

