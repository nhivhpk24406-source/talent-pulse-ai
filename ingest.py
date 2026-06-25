import os
import duckdb
from datasets import load_dataset

# Lấy token từ biến môi trường
md_token = os.environ["MOTHERDUCK_TOKEN"]
hf_token = os.environ["HF_TOKEN"]

# 1. Tải dataset từ Hugging Face
dataset = load_dataset(
    "Umer112233/employee-burnout-turnover-prediction-800k",
    split="train",
    token=hf_token
)
df = dataset.to_pandas()

# 2. Kết nối MotherDuck
con = duckdb.connect("motherduck:")

# 3. Di chuyển ngữ cảnh làm việc vào database "BRONZE LAYER"
# Vì tên database có dấu cách (khoảng trắng), bắt buộc phải bọc trong dấu nháy kép ""
con.execute('USE "BRONZE LAYER";')

# 4. Ingest vào đúng BRONZE LAYER -> schema main -> bảng bronze_employee
con.execute("CREATE OR REPLACE TABLE bronze_employee AS SELECT * FROM df")

# 5. Đóng kết nối để đảm bảo dữ liệu được đồng bộ (commit) hoàn toàn lên Cloud
con.close()

print("✅ Hugging Face dataset ingested into MotherDuck BRONZE LAYER")
