import os
import subprocess

# 修改成你的 TensorBoard log 資料夾
log_dir = r"D:\My_Master_Project\runs"

# 確認路徑存在
if not os.path.exists(log_dir):
    raise FileNotFoundError(f"找不到 TensorBoard log: {log_dir}")

print("Starting TensorBoard...")
print(f"Log directory: {log_dir}")

subprocess.run([
    "tensorboard",
    "--logdir",
    log_dir,
    "--port",
    "6006"
])