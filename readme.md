# DSC-DCE+：輕量化零參考低光影像增強網路

國立陽明交通大學電控工程研究所碩士論文之程式碼，論文題目為「DSC-DCE+：基於混合式深度可分離卷積與可微分直方圖均衡化損失之輕量化零參考低光影像增強網路」。

## 研究簡介

低光影像增強要在影像品質、模型規模與推論成本之間取捨。本研究提出 DSC-DCE+，在不需成對參考影像（零參考學習）、運算資源受限的條件下提升低光影像品質：

- **混合式深度可分離卷積**：精簡模型參數與運算量，兼顧增強品質與推論效率，適合部署於有限運算資源的場域。
- **可微分直方圖均衡化損失**：將古典影像處理的直方圖均衡化設計為可微分損失函數，結合深度學習進行零參考訓練，不需成對參考影像。
- **評估方式**：使用有參考及無參考影像品質指標評估模型表現，透過消融實驗比較不同設計的優缺點，並分析理論運算量與實際執行速度之間的差異。

實驗資料集包含 LOLv1、LOLv2（Real／Synthetic）、DarkFace 與 FiveK；比較方法包含 Zero-DCE（DCE）、Zero-DCE++（DCE2plus）與 SCI，並以 DarkFace 人臉偵測回應數量觀察增強對下游任務的影響。

## Repo 結構

```text
.
├── new_code/          # 最終版程式：訓練、推論、評估與人臉偵測實驗
│   ├── model.py               # DSC-DCE+ 模型定義
│   ├── model_ablation.py      # 消融實驗模型變體
│   ├── loss.py                # 損失函數（含可微分直方圖均衡化損失）
│   ├── dataloader.py          # 資料載入
│   ├── train.py               # 訓練入口
│   ├── train_ablation.py      # 消融實驗訓練
│   ├── test_*.py              # 各資料集推論（LOLv1/LOLv2/DarkFace/FiveK/VE-LOL）
│   ├── eval_*.py              # 評估指標計算
│   ├── benchmark_efficiency.py# 效率評估（參數量、運算量、速度）
│   └── detect_darkface*.py    # DarkFace 人臉偵測實驗
├── code/              # 研究過程版本，保留實驗演進紀錄
├── DCE/               # 比較方法 Zero-DCE 模型定義
├── DCE2plus/          # 比較方法 Zero-DCE++ 模型定義
└── SCI/               # 比較方法 SCI 原始程式碼
```

`new_code/` 為論文最終版程式；`code/` 為研究過程中累積的版本，保留供追溯實驗演進。閱讀或重現論文結果請以 `new_code/` 為準。

## 環境

- Python、PyTorch（CUDA/cuDNN）、torchvision
- NumPy、Pillow、pandas、scikit-image、LPIPS、pyiqa、TensorBoard、OpenCV
- 研究當時硬體：RTX 3050 Ti（4 GB VRAM）；請依設備選擇相容的 PyTorch／CUDA 組合
- DarkFace DSFD 偵測流程另外需要 `face_detection` 套件（上游專案 hukkelas/DSFD-Pytorch-Inference）及其權重

目前未提供鎖定版本的環境檔（requirements.txt），套件版本請依上述清單自行安裝相容版本。

## 資料集與授權聲明

**本 repo 不包含任何資料集影像、模型權重與實驗輸出。** LOLv1、LOLv2 與 DarkFace 等資料集未宣告開放授權條款，慣例上僅供非商業研究使用；DarkFace 另含真人臉部影像，不宜再散佈。請依各資料集原發布單位之條款自行取得，並將影像放置於程式預期的本機路徑後再執行訓練或推論。

## 第三方程式碼

`SCI/` 為 SCI 原作者發布之程式碼，`DCE/`、`DCE2plus/` 為 Zero-DCE／Zero-DCE++ 之模型定義，版權屬各原作者，僅作為論文比較方法使用。本研究之貢獻為 `new_code/`（及 `code/` 研究過程版本）中的模型架構、損失函數與實驗程式。

## 作者

李效賢，國立陽明交通大學電控工程研究所（2026 年 12 月畢業）。
