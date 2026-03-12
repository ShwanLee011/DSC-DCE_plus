import torch
import time
import os
import sys
from thop import profile # 需要 pip install thop

# 路徑修正
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 匯入你所有的模型架構
import model
import model_vanilla
import model_original_dce


def measure_model(net, model_name, dummy_input, device):
    print(f"⏳ 正在測量 [{model_name}] ...")
    net.eval()
    
    # --- A. 計算參數量 (Params) & 計算量 (FLOPs) ---
    flops, params = profile(net, inputs=(dummy_input, ), verbose=False)
    
    # --- B. 計算推論時間 (Inference Time) ---
    # 預熱 (Warm-up)
    with torch.no_grad():
        for _ in range(50):
            _ = net(dummy_input)

    # 正式測量
    repetitions = 100
    timings = []
    
    with torch.no_grad():
        for _ in range(repetitions):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.time()
            _ = net(dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()
            
            timings.append(end - start)

    avg_time = sum(timings) / repetitions
    fps = 1 / avg_time

    return params, flops, avg_time * 1000, fps

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ 使用裝置: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 設定測試解析度 (標準測試通常用 256x256 或 512x512)
    height, width = 256, 256
    dummy_input = torch.randn(1, 3, height, width).to(device)
    print(f"📏 測試輸入解析度: {height}x{width}")
    print("-" * 60)

    # 建立模型字典，準備輪流測試
    models_to_test = {
        "DSE-DCE+ (Ours)": model.enhance_net_nosci(1.0).to(device),
        "Vanilla U-Net": model_vanilla.enhance_net_nosci(1.0).to(device),
        "Original Zero-DCE": model_original_dce.enhance_net_nosci(1.0).to(device)
    }

    results = []

    # 執行測試迴圈
    for name, net in models_to_test.items():
        params, flops, latency, fps = measure_model(net, name, dummy_input, device)
        results.append({
            "Name": name,
            "Params(K)": params / 1e3,
            "FLOPs(G)": flops / 1e9,
            "Latency(ms)": latency,
            "FPS": fps
        })

    # --- 印出漂亮的 Markdown 比較表 ---
    print("\n" + "="*80)
    print("🏆 模型複雜度與效能比較表 (Model Complexity Comparison)")
    print("="*80)
    print(f"{'模型名稱 (Model)':<20} | {'參數量 Params (K) ↓':<18} | {'計算量 FLOPs (G) ↓':<18} | {'延遲 Latency (ms) ↓':<18} | {'幀數 FPS ↑':<10}")
    print("-" * 80)
    
    for res in results:
        print(f"{res['Name']:<20} | {res['Params(K)']:<18.3f} | {res['FLOPs(G)']:<18.4f} | {res['Latency(ms)']:<18.4f} | {res['FPS']:<10.2f}")
    
    print("="*80)
    print("💡 備註: ↓ 代表越低越好，↑ 代表越高越好。")

if __name__ == '__main__':
    main()