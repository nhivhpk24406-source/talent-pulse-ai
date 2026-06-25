from datasets import load_dataset
import duckdb
import os

# Lấy token từ biến môi trường
md_token = os.environ["MOTHERDUCK_TOKEN"]
hf_token = os.environ["HF_TOKEN"]

# 1. Tải dataset từ Hugging Face
dataset = load_dataset(
    "Umer112233/employee-burnout-turnover-prediction-800k",
    split="train",
    use_auth_token=hf_token
)
df = dataset.to_pandas()

# 2. Kết nối MotherDuck
con = duckdb.connect("motherduck:")

# 3. Ingest vào Bronze Layer
con.execute("CREATE TABLE IF NOT EXISTS bronze_employee AS SELECT * FROM df")
#test
print("✅ Hugging Face dataset ingested into MotherDuck Bronze Layer")
