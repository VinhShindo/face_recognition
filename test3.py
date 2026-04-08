from huggingface_hub import snapshot_download
import os

# Định nghĩa tên mô hình và đường dẫn lưu trữ
model_id = "Qwen/Qwen3-4B"
target_dir = "/hdd1/nckh_face/VinhShindo/model" # Thay đổi đường dẫn này nếu cần

# Đảm bảo thư mục đích tồn tại
os.makedirs(target_dir, exist_ok=True)

# Tải mô hình vào thư mục chỉ định
try:
    snapshot_download(repo_id=model_id, local_dir=target_dir)
    print(f"Mô hình {model_id} đã được tải về thành công tại: {target_dir}")
except Exception as e:
    print(f"Có lỗi xảy ra trong quá trình tải mô hình: {e}")