import os
import duckdb
from datasets import load_dataset

# 1. Lấy token bảo mật từ GitHub Secrets (Biến môi trường)
md_token = os.environ.get("MOTHERDUCK_TOKEN")
hf_token = os.environ.get("HF_TOKEN")

print("🔄 Đang tải dữ liệu từ Hugging Face...")
# 2. Tải dữ liệu từ Hugging Face dưới dạng Pandas DataFrame
dataset = load_dataset(
    "Umer112233/employee-burnout-turnover-prediction-800k",
    split="train",
    token=hf_token
)
df = dataset.to_pandas()
print(f"✅ Đã tải xong {len(df):,} dòng dữ liệu từ Hugging Face.")

print("🔄 Đang kết nối và ingest dữ liệu vào MotherDuck...")
# 3. Kết nối thẳng vào database "BRONZE LAYER" để kích hoạt chế độ Read-Write
con = duckdb.connect("motherduck:BRONZE LAYER")

# 4. Tạo hoặc ghi đè bảng bronze_employee nằm trong schema main của database BRONZE LAYER
con.execute("CREATE OR REPLACE TABLE main.bronze_employee AS SELECT * FROM df;")

# 5. Đóng kết nối một cách chủ động để đồng bộ hoàn toàn dữ liệu lên Cloud đám mây
con.close()

print("🚀 [SUCCESS] Dữ liệu đã chảy thẳng vào MotherDuck BRONZE LAYER hoàn tất!")
