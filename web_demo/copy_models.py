"""
Script tự động copy các models đã train vào thư mục web_demo/saved_models/
"""

import shutil
from pathlib import Path

print("=" * 60)
print("📦 COPY MODELS VÀO WEB DEMO")
print("=" * 60)

# Đường dẫn
project_root = Path(__file__).parent.parent
web_models = project_root / "web_demo" / "saved_models"
data_processed = project_root / "data" / "processed"
results_dir = project_root / "results"

# Tạo thư mục nếu chưa có
web_models.mkdir(parents=True, exist_ok=True)

# Danh sách files cần copy
files_to_copy = [
    (data_processed / "tfidf_vectorizer.pkl", web_models / "tfidf_vectorizer.pkl"),
    (results_dir / "naive_bayes_results.pkl", web_models / "naive_bayes_results.pkl"),
    (results_dir / "logistic_regression_results.pkl", web_models / "logistic_regression_results.pkl"),
    (results_dir / "linear_regression_results.pkl", web_models / "linear_regression_results.pkl"),
]

# Copy files
copied = 0
for src, dst in files_to_copy:
    if src.exists():
        shutil.copy2(src, dst)
        print(f"✅ {src.name}")
        copied += 1
    else:
        print(f"❌ Không tìm thấy: {src.name}")

print("\n" + "=" * 60)
print(f"📊 Kết quả: Đã copy {copied}/{len(files_to_copy)} files")
print("=" * 60)

if copied == len(files_to_copy):
    print("\n✅ Hoàn thành! Bạn có thể chạy web demo:")
    print("   cd web_demo")
    print("   streamlit run app.py")
else:
    print("\n⚠️ Một số files chưa được copy.")
    print("   Hãy chạy 'python run_all.py' trước để train models!")
