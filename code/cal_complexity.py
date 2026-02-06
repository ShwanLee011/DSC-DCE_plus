import torch
import time
import os
import sys
from thop import profile # 需要 pip install thop

# 路徑修正
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import model

def measure_efficiency():
    # 1. 設定裝置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ 使用裝置: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 2. 載入模型 (不用載入權重，因為我們只看架構大小)
    # scale_factor=1.0 是 Zero-DCE 預設
    DCE_net = model.enhance_net_nosci(1.0).to(device)
    DCE_net.eval()

    # 3. 建立一個「虛擬輸入」 (Dummy Input)
    # 通常學術界標準是測 256x256 或 512x512 的圖片
    # 格式: [Batch, Channel, Height, Width]
    height = 256
    width = 256
    dummy_input = torch.randn(1, 3, height, width).to(device)

    print(f"📏 測試輸入解析度: {height}x{width}")
    print("-" * 40)

    # --- A. 計算參數量 (Params) & 計算量 (FLOPs) ---
    flops, params = profile(DCE_net, inputs=(dummy_input, ), verbose=False)
    
    print(f"📦 參數量 (Parameters): {params / 1e3 :.3f} K (千)")
    print(f"🧮 計算量 (FLOPs):      {flops / 1e9 :.4f} G (十億)")
    print("(註: FLOPs 越低代表越省電、越輕量)")

    # --- B. 計算推論時間 (Inference Time) ---
    # 必須先預熱 (Warm-up)，讓 GPU 進入工作狀態
    print("\n🔥 正在預熱 GPU...")
    with torch.no_grad():
        for _ in range(50):
            _ = DCE_net(dummy_input)

    # 正式測量 (跑 100 次取平均)
    repetitions = 100
    timings = []
    
    print(f"⏱️ 開始測速 (跑 {repetitions} 次取平均)...")
    with torch.no_grad():
        for _ in range(repetitions):
            # 同步時間 (GPU 是非同步的，一定要加 sync 才會準)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.time()
            _ = DCE_net(dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()
            
            timings.append(end - start)

    avg_time = sum(timings) / repetitions
    fps = 1 / avg_time

    print("-" * 40)
    print(f"🚀 平均推論時間 (Latency): {avg_time * 1000 :.4f} ms (毫秒)")
    print(f"🎞️ 每秒幀數 (FPS):        {fps :.2f}")
    print("=" * 40)

if __name__ == '__main__':
    measure_efficiency()