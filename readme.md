# 碩士研究成果與程式資料說明

本專案整理低照度影像增強研究的程式碼、模型權重、測試資料、實驗輸出與論文相關檔案。以下說明各資料夾的用途，以及從影像推論到結果評估的大致流程。

## 專案結構

```text
.
├── code/                               # 訓練、推論與評估程式
│   ├── train_lol2.py                   # 本研究模型訓練入口
│   ├── model.py                        # 本研究模型定義
│   ├── loss.py                         # 損失函數
│   ├── dataloader.py                   # 資料載入
│   ├── 競品/                            # DCE、DCE2plus 權重與 SCI 程式
│   ├── test(infrerence)/                # 影像推論及消融實驗測試程式
│   ├── evaluation/                     # 對推論結果計算評估指標
│   └── Face detector/                  # DarkFace 人臉偵測實驗程式(增強以及評估)
├── Test Images/                        # 測試資料集影像、Ground Truth 與 DarkFace 資料
├── Test results/                       # 本研究模型與競品的推論結果
├── Training Images(LOLV2 Real+Syn)/    # LOLv2 Real 與 Synthetic 訓練影像
├── snapshot/                           # 最終版的模型權重
├── Ablation snapshot/                  # 消融實驗 A–E 組的 Epoch 權重，詳情請見論文
├── face_detector/                      # OpenCV SSD 人臉偵測器設定與權重(輔助的人臉偵測)
├── Ablation_Eval/                       # 消融實驗評估輸出 CSV
├── Eval_summary/                        # 彙整的基準、消融及效率評估結果
├── 論文LaTeX Files &圖片/               # 論文 LaTeX 專案與圖片
├── 論文完稿.pdf                         # 論文定稿
└── 口試PPT .pptx                        # 口試簡報
```

## 程式碼說明

### 本研究模型

`code/` 根目錄的 Python 檔案構成本研究模型的主要訓練元件：

- `train_lol2.py`：訓練流程入口。
- `model.py`：模型架構。
- `loss.py`：訓練所使用的損失函數。
- `dataloader.py`：資料集讀取與批次資料載入。

`train_lol2.py` 預設會從專案根目錄的 `Training Images(LOLV2 Real+Syn)/Train/` 載入訓練影像，因此整包資料搬到其他電腦或磁碟後，只要保留這個相對資料夾結構即可，不必修改程式內的絕對路徑。若訓練資料放在其他位置，可用 `--train_data` 指定資料夾：

```bash
python code/train_lol2.py --train_data "/path/to/your/Train"
```

Windows PowerShell 範例：

```powershell
python .\code\train_lol2.py --train_data "D:\datasets\LOLv2\Train"
```

程式會在開始訓練前檢查資料夾是否存在及是否包含 `.jpg`／`.png` 影像。權重快照與 TensorBoard log 會輸出到專案根目錄下新建的 `snapshot_<時間>_lol2/` 和 `runs/`。

### 測試推論與評估的互動輸入

測試和評估程式以互動提示取得路徑，不需要在命令列傳入 `--snapshot_folder` 之類的參數：

- 本研究模型／消融模型 snapshot 推論：執行 `python ".\code\test(infrerence)\test_ablation.py"`。程式會詢問 snapshot 資料夾、模型類型與測試影像資料夾；一般 `train_lol2.py` 訓練出的模型選 `E`，消融實驗則選與權重資料夾相符的 A–E。`Ablation snapshot/` 目前包含 A、B、C、D、E 各組的 `Epoch48.pth`；A–D 模型架構由 `論文LaTeX Files &圖片/Master/prism-uploads/model_ablation.py` 提供。snapshot 資料夾需含 `Epoch*.pth`，也可輸入資料包外的本機路徑。結果會按 snapshot 名稱建立子資料夾，Epoch 結果名稱會標出 LOLv2 Real／Synthetic，方便直接交給 `eval_lolv2.py` 評估。
- LOLv1／LOLv2 競品推論：`test_dce_lol1.py`、`test_dce_lol2.py` 會詢問測試影像資料夾，預設使用 `Test Images/` 內附資料；DCE 和 DCE2plus 模型與權重從 `code/競品/` 載入，輸出寫到 `Test results/`。SCI 的獨立腳本是 `code/競品/SCI/test_sci.py`；資料包沒有 SCI `.pt` 權重，執行時需提供或輸入權重檔路徑。
- 評估程式讀取的是 **推論結果資料夾**，不是 snapshot。`eval.py` 和 `eval_lolv2.py` 會詢問 result 資料夾及 Ground Truth 路徑；LOL-v2 預設 Ground Truth 指向本資料包的 `Test Images/test_lolv2_real_gt/`、`test_lolv2_syn_gt/`。競品專用評估程式會詢問結果根資料夾，並使用資料包內的 LOL-v2 Ground Truth；LOL-v1 Ground Truth 若不在資料包內，需在提示時提供自己的路徑。
- DarkFace 競品推論會詢問 DarkFace 影像資料夾，預設使用 `Test Images/darkface_image/`；競品結果寫入 `Test results/`，並從 `Test results/result_darkface/Epoch48/` 重新計算本研究模型的 NIQE（輸出影像目前為 5,394 張，少於 6,000 張輸入）。

範例：在專案根目錄開啟終端機後執行下列命令，再依提示貼上資料夾路徑：

```powershell
python ".\code\test(infrerence)\test_ablation.py"
python ".\code\evaluation\eval_lolv2.py"
```

## 快速上手：用現有權重重跑 LOLv2

在專案根目錄開啟 PowerShell。這個流程使用資料包內的 `snapshot/Epoch48.pth`，不需先重新訓練：

1. 依下方環境說明安裝 Python 套件；目前沒有鎖定版本的環境檔。
2. 啟動推論：

   ```powershell
   python ".\code\test(infrerence)\test_ablation.py"
   ```

3. 提示時依序輸入 `snapshot`、模型類型 `E`，再按 Enter 使用預設測試集 `Test Images/test_lolv2_real/`。若要跑 Synthetic，輸入 `Test Images/test_lolv2_syn/`。
4. 結果會寫到 `Test results/result_snapshot/`，Epoch 結果資料夾會標示 Real 或 Synthetic。
5. 評估時執行：

   ```powershell
   python ".\code\evaluation\eval_lolv2.py"
   ```

   輸入結果根資料夾 `Test results/result_snapshot/`；Ground Truth 提示可按 Enter 使用資料包內的 LOLv2 預設路徑。評估 CSV 會存到該結果資料夾。

若要從頭訓練，可執行 `python .\code\train_lol2.py`。程式預設讀取資料包內的 `Training Images(LOLV2 Real+Syn)/Train/`，輸出新的 snapshot 和 TensorBoard logs。訓練超參數以 `train_lol2.py` 內的預設值為準。

## 復現範圍與限制

資料包提供本研究程式、訓練影像、Epoch48 權重、消融 A–E 權重、LOLv2 測試影像與 Ground Truth，以及多數預先產生的結果。上面的流程可作為 LOLv2 推論與評估的起點；目前尚未在乾淨環境完成端到端驗證，因此不能保證不同電腦上的套件組合會直接相容。

完整重現論文所有基準與數字仍需要額外處理：

- 環境版本未鎖定；請參考論文第 4 章「實驗設定」的 RTX 3050 Ti 硬體與訓練配置，再依接手設備的 RTX／CUDA 選擇相容的 PyTorch 環境。
- 資料包沒有 LOLv1 Ground Truth，無法只靠此資料包重算 LOLv1 全參考指標。
- SCI 程式已提供，但 SCI `.pt` 權重未附；需另行取得並記錄來源。
- DSFD 使用 GitHub 安裝的 `face_detection` 套件及外部權重鏡像；套件 commit 與下載檔需另行記錄。現有 DSFD 全量表的 Ours 欄有錯，需先修復後再分析。
- `Test results/` 與評估報表是既有實驗產物；重新訓練或推論後的結果可能因套件版本、硬體及權重不同而不完全相同。

### 競品與基準方法

`code/競品/` 收錄論文比較方法的程式、模型檔案及權重。目前 `DCE`、`DCE2plus` 含 `Epoch99.pth`；`SCI` 目前只有程式碼，未附 `.pt` 權重，因此執行 SCI 推論需另行取得與模型相符的公開權重。各方法原始論文、授權與權重來源請以其原始發布資訊為準。

### 測試推論

`code/test(infrerence)/`（資料夾名稱沿用目前檔案命名）放置測試／推論程式，例如 LOLv1、LOLv2、DarkFace 基準測試、消融測試及個人影像測試。此階段讀取測試影像和模型權重，輸出增強後影像。

### 評估

`code/evaluation/` 放置推論完成後計算評估指標的程式。評估程式讀取推論結果；有 Ground Truth 的資料集可用於全參考評估。彙整後的表格與報告存放於 `Eval_summary/`，消融實驗的 CSV 則存放於 `Ablation_Eval/`。

### DarkFace 人臉偵測

`code/Face detector/` 專門處理 DarkFace 相關的人臉偵測實驗。程式會比較原始或增強影像輸入人臉偵測器後的偵測回應／數量，用來觀察影像增強對人臉偵測表現的影響。相關測試影像與標註資料位於 `Test Images/darkface_image/` 和 `Test Images/darkface_label/`，輸出結果位於 `Test results/result_darkface/`。

`detect_darkface_compare.py` 使用 OpenCV SSD；其模型設定與權重在根目錄 `face_detector/`。DSFD 主批次程式 `detect_darkface_dsfd.py` 位於 `code/Face detector/`，輸入與輸出路徑對應 `Test Images/darkface_image/` 和 `Test results/result_darkface/Epoch48/`；論文材料 `Master/prism-uploads/` 保留原始工作版本。

DSFD 的安裝套件與模型權重來源不同：

- **Python 套件**：程式使用 `face_detection` API，安裝來源是上游 GitHub 專案 [`hukkelas/DSFD-Pytorch-Inference`](https://github.com/hukkelas/DSFD-Pytorch-Inference)，不是 Hugging Face 鏡像。上游建議指令為 `pip install git+https://github.com/hukkelas/DSFD-Pytorch-Inference.git`；若安裝時 build isolation 找不到 PyTorch，再試 `pip install --no-build-isolation git+https://github.com/hukkelas/DSFD-Pytorch-Inference.git`。此資料包沒有內含套件原始碼或鎖定安裝 commit；若要重現，請記錄實際安裝的 Git commit。上游專案目前仍可公開存取，但其預設分支安裝不等於固定版本。
- **DSFD 權重**：程式把上游套件原本使用的 NTNU 權重下載網址覆寫為 Hugging Face 上的第三方權重鏡像 [`wzkang/FaceDetection-DSFD`](https://huggingface.co/wzkang/FaceDetection-DSFD/blob/6e7183ae8338d6e573021bdf146c78d50f48deee/WIDERFace_DSFD_RES152.pth)。目前程式已固定鏡像 commit；檔案 SHA-256 為 `76ea889083f2dddaa87cbaf4cff6bb70e3e34c83fb0ab8de7b2df15eaf78caf1`。若使用自己取得的權重，可設定環境變數 `DSFD_WEIGHTS_PATH` 指向本機 `.pth` 檔。

DSFD 執行仍需要網路來安裝套件與下載權重（除非兩者已在本機備妥）。若原始套件版本或下載來源無法取得，需先準備相容的套件原始碼／wheel，並記下版本；鏡像只替代權重下載來源，不能替代 Python 套件。注意目前 `DETECTION_COMPARE_DSFD_FULL.csv` 有 6,000 列，但 Ours 欄全為 0；checkpoint 有 6,000 筆，本研究模型偵測總數在 `DETECTION_COMPARE_DSFD_new.csv` 中列為 13,286。請先執行 `python ".\code\Face detector\rebuild_dsfd_full_csv.py"` 產生 `_repaired.csv`；`darkface_dsfd_demo.py` 會優先讀取修復版。`darkface_label/` 的標註檔目前未被這幾支偵測數量比較程式讀取，因此現有輸出是偵測器回應數量的比較，不是依 GT 算出的 precision、recall 或 mAP。

## 資料與結果資料夾

- `Training Images(LOLV2 Real+Syn)/`：本研究訓練使用的 LOLv2 Real 與 Synthetic dataset。
- `Test Images/`：測試輸入影像與資料集標註，包含 LOLv1（15 張）、LOLv2 Real／Synthetic 各 100 張測試影像及各自 100 張 Ground Truth，另有 6,000 張 DarkFace 影像與 6,000 個 `.txt` 標註檔。此資料包沒有 LOLv1 Ground Truth。
- `Test results/`：保存推論產生的影像結果，包含本研究模型與競品在 LOLv1／LOLv2 等資料集上的結果。競品結果資料夾名稱以 `result_baseline` 開頭，例如 `result_baseline_DCE_LOLv1`、`result_baseline_DCE2plus_LOLv2_Real`；本研究模型的結果資料夾名稱包含 `lolv2_trained`，例如 `result_lolv2_HE2.5_lol2_trained`。DarkFace 的本研究結果在 `result_darkface/Epoch48/`；競品重新推論時會輸出到 `result_darkface_DCE/`、`result_darkface_DCE2plus/` 和 `result_darkface_SCI/`。
- `snapshot/`：目前根目錄可見的模型權重快照（例如 `Epoch48.pth`）。競品權重則放在 `code/競品/`。執行推論時請確認程式指定的權重檔與實驗設定相符。
- `Ablation snapshot/`：消融組 A–E 的 `Epoch48.pth`，以 `A/`、`B/`、`C/`、`D/`、`E/` 分組；執行 `test_ablation.py` 時輸入所選組別的資料夾，再選相同模型代號。
- `face_detector/`：OpenCV SSD 使用的 `deploy.prototxt` 和 `res10_300x300_ssd_iter_140000.caffemodel`。DSFD 使用不同套件／權重，不是這兩個檔案。
- `Test results/result_darkface/Epoch48/`：目前有 5,394 張 DarkFace 增強結果影像及偵測 CSV；輸入集有 6,000 張，所以影像輸出並非全數齊全。DSFD 的 `DETECTION_COMPARE_DSFD_FULL.csv` 有 6,000 列，但本研究模型欄位目前全為 0；修復方式見下方人臉偵測說明。
- `Ablation_Eval/`、`Eval_summary/`：評估數據與整理後的實驗報告，不是原始測試影像。

## 交接時建議先看

1. **先讀論文和研究交接文件**：論文定稿在根目錄的 `論文完稿.pdf`；LaTeX 原始稿入口是 `論文LaTeX Files &圖片/Master/main.tex`。研究背景、方法細節與論文敘事另整理在 `論文LaTeX Files &圖片/Master/prism-uploads/Research Handoff Document.md`。
2. **區分程式與論文寫作材料**：`code/` 收錄目前整理的訓練、推論與評估程式。`論文LaTeX Files &圖片/Master/prism-uploads/` 是論文撰寫期間收集的工作材料，包含當時使用的程式、報表、簡報、講稿和研究交接文件，可用來回看寫作與實驗整理脈絡；其中程式或報表若要重跑／引用，請和 `code/` 及根目錄彙整結果核對版本與設定。
3. **辨認不同結果的層級**：`Test results/result_lolv2_HE2.5_lol2_trained/` 下有以資料集和 Epoch 命名的子資料夾，例如 `result_lolv2_Real_captured_Epoch48`、`result_lolv2_Synthetic_Epoch75`。每個 Epoch 資料夾存放該次推論影像；這些是不同檢查點的結果，不應在未確認實驗設定前混在一起比較。競品結果則以 `result_baseline` 開頭，通常再依資料集和 Epoch 分層。
4. **評估表格要回查設定**：`Eval_summary/` 與 `Ablation_Eval/` 有多個不同日期、資料集、Epoch 或 loss 設定的 CSV／Excel 報表。比較數字前請核對檔名、欄位和對應的結果資料夾；相似檔名不代表同一組實驗。
5. **LaTeX 資料夾含有建置產物**：`Master/` 同時有論文 `.tex` 原稿、模板檔，以及 `.aux`、`.log`、`.fls` 等編譯產物。修改論文時從 `main.tex` 和章節檔追內容；根目錄的 `論文完稿.pdf` 是交付版參考。

## 目前資料量概況

以下數量是本次盤點時的檔案概況，僅供接手者估算資料規模；資料夾內容若更新，數量會跟著變動。

| 資料夾 | 約略內容 |
| --- | --- |
| `Training Images(LOLV2 Real+Syn)/` | 1,589 張 PNG，約 426 MB |
| `Test Images/` | 約 12,415 個檔案、4.3 GB；含 LOLv1（15 張）、LOLv2 Real／Synthetic 測試影像及 Ground Truth，另有 6,000 張 DarkFace 影像和 6,000 個標註文字檔 |
| `Test results/` | 約 20,843 個檔案、5.3 GB；含本研究各 Epoch 輸出、競品基準結果與 DarkFace 偵測結果 |
| `code/` | 訓練、測試、評估及人臉偵測程式；另含競品程式和權重 |
| `Ablation snapshot/` | A–E 五組各一份 Epoch48 權重 |
| `face_detector/` | OpenCV SSD 偵測器的設定和權重 |
| `Test results/result_darkface/Epoch48/` | 5,394 張影像及 DSFD 偵測 CSV；與 6,000 張輸入相比，輸出影像不完整 |
| `Eval_summary/`、`Ablation_Eval/` | 彙整報表與消融實驗 CSV |

## 重現實驗前要確認

- 確認使用的程式版本、權重檔、資料集（Real／Synthetic／LOL-v1）、Epoch 與 loss 設定一致，並記下對應輸出資料夾。
- 環境請參考論文第 4 章「實驗設定」中的硬體與訓練配置；研究當時使用 RTX 3050 Ti（4 GB VRAM）。不同 RTX 型號請選用與該 GPU／CUDA 相容的 PyTorch 組合。資料包沒有 `requirements.txt`、conda 環境檔或版本鎖定檔；程式直接使用 PyTorch／torchvision、NumPy、Pillow、pandas、scikit-image、LPIPS、pyiqa、TensorBoard、OpenCV，DSFD 流程另外需要 `face_detection` 套件。
- `Test Images` 的 Ground Truth 以 `*_gt` 資料夾區分；DarkFace 標註為 `.txt`。使用評估程式前確認影像檔名能與 Ground Truth／標註配對。
- 專案內沒有 `test_lolv1_gt/`；LOLv1 指標評估需要另外準備 high/ground-truth 影像並在程式提示時提供路徑。
- 根目錄的 `口試PPT .pptx` 是口試簡報；`Master/prism-uploads/` 保存論文撰寫期間的簡報、講稿與其他工作材料，可作為研究整理過程的參考。

## 實驗流程概覽

```text
Training Images + code/train_lol2.py
                │
                ▼
         訓練模型／保存權重
                │
Test Images + 權重 + code/test(infrerence)/
                │
                ▼
          Test results/
           ├── code/evaluation/ → Eval_summary/、Ablation_Eval/
           └── code/Face detector/ → DarkFace 偵測結果
```

> `Test Images/` 是測試輸入 dataset；本研究模型與競品的推論結果整理在 `Test results/`。本 README 說明目前資料夾的用途與研究流程；實際執行參數、權重路徑及環境需求請以各 Python 程式內的設定為準。
