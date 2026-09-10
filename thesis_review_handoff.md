# DSC-DCE+ 論文審查交接文件
# 新聊天室使用，接續論文 PDF 審查工作

---

## 研究基本資訊

**論文題目（暫定）**
DSC-DCE+: A Lightweight Zero-Reference Low-Light Image Enhancement Network via Hybrid Depthwise-Separable Convolution and Differentiable Histogram Equalization Loss

**學校：** 國立陽明交通大學
**格式規範：** A4，上下 2.5cm，左 3cm，右 2cm，頁碼置中

---

## 核心技術決策（不能改動）

### 架構
- 7 層 CNN + U 形 skip connection（**不是 U-Net，沒有 downsampling/upsampling**）
- e_conv1、e_conv7：標準 Conv（保留）
- e_conv2~e_conv6：DSConv（替換）
- 輸出 24ch 獨立曲線（對比 DCE++ 的 3ch 共用）
- 參數量：24,312（Zero-DCE 79,416 / DCE++ 10,561 / SCI 推論 258）

### Skip connection 方式
- e_conv5 輸入 = cat(x3, x4) → 64ch
- e_conv6 輸入 = cat(x2, x5) → 64ch
- e_conv7 輸入 = cat(x1, x6) → 64ch

### 損失函數與權重
```
L_total = L_spa(×1) + L_col(×5) + L_exp(×10) + L_tv(×200) + L_HE(×2.5)
```
- L_HE：Gaussian KDE（σ=0.01）+ KL divergence
- L_TV 作用在曲線參數圖 A，不是增強後影像
- L_Spatial：4×4 AvgPool
- L_Exp：16×16 AvgPool，目標值 0.6
- L_Color：全局通道均值

---

## 實驗數字（已確認版本，以這些為準）

### 主要量化比較（Epoch 105）

| Method | Train | LOL-V1 PSNR | LOL-V2 Real PSNR | LOL-V2 Syn PSNR | LPIPS(Real) |
|--------|-------|-------------|-----------------|-----------------|-------------|
| Zero-DCE | SICE P1 | 9.91 | 18.06 | 17.76 | 0.313 |
| Zero-DCE++ | SICE P1 | 15.14 | 18.21 | 18.03 | 0.316 |
| SCI | self-sup | 14.85 | 17.36 | 15.43 | 0.307 |
| DSC-DCE+ (Ours) | LOL-V1 | 16.74 | **18.56** | 17.08 | **0.304** |

### 消融實驗（固定 Epoch 105，LOL-V2 Real PSNR）

| 組別 | 架構 | L_HE | Params | PSNR |
|------|------|------|--------|------|
| A | Full Conv | No | 79,416 | 9.962 |
| B | Full DSConv | No | 11,926 | 8.1368 |
| C | Hybrid | No | 24,312 | 9.9227 |
| D | Full Conv | Yes | 79,416 | 8.0784 |
| E（Ours）| Hybrid | Yes | 24,312 | **18.558** |

### DarkFace 結果

**DSFD（Primary detector）**
- Input: 9,237 臉
- Zero-DCE: 11,690（1.3×，conf 0.867）
- Zero-DCE++: 13,740（1.5×，conf 0.866）
- SCI: 12,681（1.4×，conf 0.867）
- DSC-DCE+: 13,253（1.4×，conf **0.868** ← 最高）

**OpenCV ResNet-SSD（Supplementary，conf=0.5）**
- Input: 8 臉
- DSC-DCE+: 151 臉（18.9×）← 四個方法最高

**NIQE（DarkFace，DSC-DCE+ only）**
- Input baseline: 4.2234
- Epoch 105: 3.3518（改善 20.7%）
- ⚠️ NIQE 只用於 Epoch 選擇佐證和增強前後比較，不做跨模型比較

### Epoch 選擇依據
- LOL-V2 Real 在 Epoch 105 達到峰值（18.56 dB）
- Epoch 110 下滑（18.33）
- LOL-V1 持續上升到 Epoch 120（18.82）→ 過擬合訓練域

---

## 各章審查結果彙整

### Chapter 1 Introduction ✅ 大致沒問題
**需要修改：**
- MAE 前後不一致：Section 1.5 提到 MAE，但主要結果表格如果沒有 MAE，需要刪掉這個提及
- 圖片檔案需存在：`figures/chapter1/research_objectives.png`

### Chapter 2 Related Work
**需要修改：**
- ⚠️ KL divergence 方向：表格寫 `D_KL(u||p)`，需確認和 loss.py 一致（全論文統一）
- SCI 訓練資料說法改成「self-supervised（具體訓練影像未公開說明）」
- 確認 `\cite{avi2023differentiablehistogram}` 是真實存在的論文，不是 AI 幻覺

### Chapter 3 Methodology
**需要修改：**
- ⚠️ KL divergence 方向問題（同 Ch2）
- 確認 ε=1e-6 初始化是否真的在 model.py 裡
- λ_HE=2.5 說成「消融實驗中選出」→ 改成「固定設定」
- L_TV 公式的 2/B 正規化和外部係數 200 是否重複計算，對照 train_ablation.py 確認
- 圖片需準備：`figures/chapter3/hybrid_convolution_comparison.png` 等

### Chapter 4 Experiments
**需要修改：**
- ⚠️ Zero-DCE LOL-V1 PSNR 數字（14.8607 是 bug 修正前的錯誤值，正確應為 9.91）
- ⚠️ DarkFace NIQE 數字：論文寫 baseline=5.2279、Epoch105=3.4211，正確為 4.2234 和 3.3518
- 定性比較圖需加原始輸入欄位
- LPIPS 用的是 AlexNet 不是 VGG-16（投影片也要改）
- SCI 未出現在各資料集小表格，需加說明引導讀者去看彙整表

### Chapter 5 Ablation Study ✅ 品質最高
**需要修改：**
- 圖片路徑：`figures/chapter4/ablation_*.png` → 改成 `figures/chapter5/`
- FLOPs 數字需確認來自 benchmark_efficiency.py 實測，不是 Prism 估算

### Chapter 6 Application Scene
**需要修改：**
- ⚠️ DSFD 偵測數字：論文寫 13,249，實際跑出來是 13,253，確認哪個對
- 「不展示人臉影像」那段要刪掉，改放 DarkFace before/after 圖（教授已確認可放）
- 圖說建議：
```
左：原始低光影像（未偵測到人臉）
右：DSC-DCE+ 增強後影像（偵測到 2 張人臉，信心度 0.94 與 0.85）
偵測器：OpenCV ResNet-SSD，信心度門檻 0.5
```

### Chapter 7 Conclusion ✅ 學術誠信最高
**需要修改：**
- KL divergence 方向（同前述）
- Epoch 105 後衰退不應歸因於「L_HE 導致過度增強」，改成「對 LOL-V1 過擬合」

---

## 全論文共同問題

### ⚠️ 最優先：KL divergence 方向
全論文出現兩種寫法：
- `D_KL(u||p)`（Chapter 2、3、7）
- `D_KL(p||u)`（部分地方）

**請打開 loss.py 確認 F.kl_div 的呼叫方式：**
- `F.kl_div(input=log(p), target=u)` → 計算 D_KL(u||p)
- `F.kl_div(input=log(u), target=p)` → 計算 D_KL(p||u)

確認後全論文統一，這是最重要的技術細節。

### ⚠️ MAE 的取捨
之前討論確認 MAE 不放入主要結果（和 PSNR 冗餘）。如果論文裡真的沒有 MAE 的數字，所有提到 MAE 的地方（Ch1 Section 1.5、摘要等）都要刪掉。

---

## 不能被誤解的事項（給 AI 或人工確認用）

1. 架構不是 U-Net，沒有 encoder-decoder，沒有 downsampling/upsampling
2. Skip connection 是 channel concatenation，不是 additive
3. SCI 推論只有 258 params，訓練是 15,285，論文表格只報推論值並加 footnote
4. NIQE 不做跨模型比較，只用於增強前後對比和 Epoch 選擇佐證
5. D 組低於 A 組不代表 L_HE 無效，是固定 Epoch 下的架構收斂速度差異
6. LOL-V1 的比較需主動說明訓練集差異，LOL-V2 Real 才是主要公平基準
7. DarkFace 沒有做 AP 評估，只有偵測數量和平均信心度

---

## 程式碼重要事項（Project 內應有對應檔案）

**已修正的 bug：**
- test_dce_lolv1.py：DCE 要用 `outputs[1]`（最終增強影像），之前錯誤取 `outputs[0]`
- DCE++ 用 `outputs[0]`（正確）
- detect_darkface.py 中資料夾名稱是 `image`（無 s）

**主要腳本：**
- `test_darkface.py`：DSC-DCE+ 在 DarkFace 推論 + NIQE
- `detect_darkface.py`：OpenCV 人臉偵測比較
- `detect_darkface_dsfd.py`：DSFD 人臉偵測比較
- `eval_darkface_AP.py`：AP 評估腳本（未實際跑，DarkFace 實驗不使用 AP）
- `test_sci.py` / `eval_sci_*.py`：SCI 基準線測試

---

*本文件根據前一個聊天室的完整對話整理*
*如有數字疑問，請以學生本人確認為準*
