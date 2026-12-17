# 1.0.0 發布驗證

這裡分開回答三個問題：計算結果是否正確、同一台機器上的版本差異、
以及哪些量測可以作為未來的效能基線。**統計或效能報告不能取代套件安裝、
相容性測試或發布核准。** 影響計時的原因及對照實驗見[波動分析](measurement-variance.md)。

## 固定主機版本比較

比較 [v0.7.1](https://github.com/Funtrollor/renewable-huber/commit/835cdfd4c9ff86c9cf22c2d5116c49aeb5074330)
與[凍結核心](https://github.com/Funtrollor/renewable-huber/commit/b7eadff179428e62f26aacd235b9b7c43615eb2f)。
兩個原生模組在量測時的套件版本欄位都還是 0.7.1，請用完整 Git SHA 與
capability 欄位識別實作。以下為**版本更新前的程式碼**在這一台主機的
結果，不是對 PyPI wheel 或其他電腦的速度保證。

| 測量 | 嚴格通過 | 舊版 / 新版 | 同輸入方式參考 / 新版 | 新版較快的版本配對 | 最大相對 MAD（舊 / 新） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust CPU cold | 16/16 | 1.18× | 2.21× | 141/144 | 1.89% / 3.96% |
| Rust CPU steady | 13/16 | 1.28× | 2.21× | 144/144 | 8.06% / 3.79% |
| CUDA cold，host | 16/16 | 1.00× | 3.70× | 85/144 | 7.66% / 7.43% |
| CUDA cold，device | 16/16 | 1.00× | 3.77× | 92/144 | 5.92% / 9.80% |
| CUDA steady，host | 16/16 | 1.00× | 4.76× | 82/144 | 4.11% / 4.85% |
| CUDA steady，device | 16/16 | 1.01× | 4.51× | 91/144 | 4.54% / 5.39% |

每列有 16 組，各 9 輪。版本欄先對每組取 9 個對齊的新版 / 舊版時間比中位數，
再對倒數取跨組中位數。參考欄是每組參考時間中位數除以新版時間中位數，
再跨組取中位數。**大於 1 代表新版較快**。參考實作為同一候選樹內的
NumPy 或 CuPy，並不是 0.7.1。配對勝數比較同一輪中的新舊原生實作。
每種算例的權重相同，區塊內重複次數不視為獨立樣本。

96 個原生比較中有 93 個通過所有條件。兩版所有批次收斂；每個原生算例
的迭代數及最後一批診斷目標值在九輪間不變，兩版的中位數也一致。
這只檢查紀錄上的摘要，完整狀態另以數值測試驗證。

### 例外與取捨

- CPU cold 通過；CPU steady 原始判定是 **FAIL**。只有下列三組的
  0.7.1 相對 MAD 超過 5%。三組新版共 27/27 組配對較快，兩版該算例的
  迭代次數及診斷目標值在九輪內固定。順序漂移與相同舊版的獨立控制支持
  主機時序變化；不能由此辨識單一背景事件。這次依維護者的決定略過
  環境噪聲，**不**把它改成通過，不拿這筆資料更新基線或自動選擇後端。
- NumPy 的速度高度依賴 BLAS 供應商和執行緒數。此處不是最佳化後的
  單執行緒 BLAS 對照。cold 的 NumPy 最大相對 MAD（舊 / 新）為
  46.94% / 34.49%；原生門檻限制的是原生 MAD，不是參考端的 MAD。
- CUDA cold 通過 32/32，但執行結束時沒有即時的主機快照，只有啟動前和
  過後補記的資料，故也只列為診斷。固定主機上低於約 10% 的版本差異
  不足以宣稱 GPU 加速。兩種輸入方式分開計算，沒有把傳輸時間算到另一方。
- CUDA steady 通過 32/32。測量期間確認桌面有硬體影片解碼活動，
  因此不升為空閒主機基線。這兩輪 GPU 的主機 CPU 親和性皆受限，
  CuPy 比值只用於此測試條件。

| CPU steady 例外 | 舊版 / 新版 ms | 舊版 / 新版相對 MAD |
| --- | ---: | ---: |
| reference float64，無懲罰 | 59.46 / 47.60 | 8.06% / 3.54% |
| streaming float64，L1 | 118.49 / 75.03 | 5.62% / 2.87% |
| wide float32，L1 | 16.59 / 12.74 | 5.31% / 1.80% |

### 共用桌面 GPU 的額外負載

這輪 steady A/B 期間有其他桌面工作。從中途開始另用 `nvidia-smi`
約每兩秒取樣一次，531 筆中有 451 筆觀察到非零硬體解碼利用率，
中位 1%、最大 3%。溫度 53.73–64.07 °C，
SM 時脈 3022–3067 MHz；未讀到軟體或硬體溫控降頻，
有 136 筆讀到軟體功耗上限旗標。這些是整張卡的低頻取樣，不是
各工作的獨佔用量。解碼利用率的百分比也不能直接換算成運算吞吐損失。

用連續輪次檔案完成時間劃分時段，排除取樣開始前或只覆蓋一部分的時段，
餘 14 個版本輪次。每個算例的時間除以各自同版本九輪中位數，
再取該輪 32 項的中位數。下表按時段內功耗旗標比例事後分組，只作描述，
定義 `1.000` 為該算例的通常耗時。

| 有功耗旗標的取樣比例 | 版本輪次 | Native CUDA | CuPy |
| --- | ---: | ---: | ---: |
| 少於一半 | 11 | 1.000 | 1.000 |
| 一半或以上 | 3 | 1.013 | 1.011 |

另按同一批時段的解碼取樣分組：全部取樣都有解碼活動的 7 個時段，
原生與 CuPy 的相對耗時中位數各為 1.010、1.010；部分有活動的 6 個
時段為 0.976、0.957；唯一沒有讀到活動的完整時段為 0.8347、0.8355。
兩個後端一起變快，而該時段是最後一輪的舊版。這是共用主機影響的線索，
不是影片播放的因果估計，也不能把最後一輪的差異單獨算成版本退步。

時段也含子程序啟動、建構資料與暖機，不具備單次更新的時間解析度。
沒有專門開關桌面負載的隨機對照，不能將功耗旗標、解碼活動或溫度當成
先前慢樣本的已證實原因。即使計時通過也不採為空閒機器基線。
[分時段統計](https://github.com/Funtrollor/renewable-huber/blob/main/benchmarks/diagnostics/v100/gpu-steady-intervals.json)
只記錄彙整數字，不包含程序名單。

### 限制 CPU 排程是否偏向某個 GPU 後端？

用相同核心與資料，在一個測試程序中輪換兩種引擎、兩種輸入與兩種親和性
（允許全部 24 個邏輯處理器，或只允許 16 號）。每種生命週期八輪，
每種配置在每個順序位置各出現一次。選取 latency、reference 的 float32
無懲罰、wide 的 float64 無懲罰及 streaming 的 float32 L1，分別以
64、24、12、12 次為一區塊。cold 和 steady 各 256 區塊，資料指紋與
版本對照相符，同一算例、引擎與輸入的迭代摘要及診斷目標值在兩種
親和性間一致。所有比值先逐輪相除再取中位數；最後兩欄小於 1 表示
該後端在固定設定下比較快。

| 生命週期 | 算例 / 輸入 | 全部：CuPy / native | 固定：CuPy / native | 比值：固定 / 全部 | native 固定 / 全部 | CuPy 固定 / 全部 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cold | latency/host | 4.04 | 3.51 | 0.89 | 1.07 | 1.07 |
| cold | latency/device | 3.80 | 3.36 | 0.93 | 1.08 | 0.97 |
| cold | reference/host | 2.96 | 2.52 | 0.93 | 0.99 | 0.91 |
| cold | reference/device | 3.54 | 3.10 | 0.94 | 0.95 | 0.96 |
| cold | wide/host | 2.08 | 2.06 | 1.01 | 1.00 | 0.99 |
| cold | wide/device | 2.12 | 2.15 | 1.02 | 0.98 | 0.96 |
| cold | streaming/host | 7.84 | 6.21 | 0.77 | 0.99 | 0.74 |
| cold | streaming/device | 8.64 | 9.27 | 1.07 | 0.96 | 0.95 |
| steady | latency/host | 7.04 | 6.10 | 0.92 | 1.14 | 1.01 |
| steady | latency/device | 6.26 | 5.12 | 0.80 | 1.21 | 0.94 |
| steady | reference/host | 3.23 | 2.84 | 0.88 | 1.01 | 0.92 |
| steady | reference/device | 4.26 | 3.69 | 0.84 | 1.06 | 0.93 |
| steady | wide/host | 2.09 | 2.10 | 0.99 | 1.00 | 0.99 |
| steady | wide/device | 2.13 | 2.09 | 0.95 | 1.01 | 0.99 |
| steady | streaming/host | 7.19 | 6.43 | 0.90 | 1.02 | 0.94 |
| steady | streaming/device | 8.57 | 10.34 | 1.16 | 1.01 | 1.21 |

兩種設定下原生的配對時間中位數都較短，但排程對兩個後端的影響不一致。
例如 streaming host cold 固定後 CuPy 時間約為原本的 74%，但 streaming
device steady 是 121%。不能把限制 CPU 下的比值推廣到一般桌面；
這些是四個選定算例，並非重新執行所有版本對照。

```bash
python -m scripts.benchmarks.diagnose_gpu_affinity --summarize benchmarks/diagnostics/v100/affinity-cold.json
python -m scripts.benchmarks.diagnose_gpu_affinity --summarize benchmarks/diagnostics/v100/affinity-steady.json
# 實機需 psutil、CuPy 及同版 native CUDA，請選可用處理器，另一組改用 steady 和新檔名。
python -m scripts.benchmarks.diagnose_gpu_affinity --processor 16 --lifecycle cold --output build/affinity-new.json
```

## 用 Nsight 區分 GPU 計算與提交、等待

對 streaming 的 float32 L1、device 輸入做四組反轉順序的 Nsight Systems
剖析，使用[修正版本辨識的工具](https://github.com/Funtrollor/renewable-huber/commit/ae66ef4e73acc5ac3ba98bd18f505268efbf2d00)。
seed 45、steady，關閉 CUDA Graph 與 TF32；暖機兩次，每個 trace 量三次完整資料流。
八筆全部是 48 批、189 次迭代、2,124 次 kernel、339 次 stream 同步。
下表以毫秒列出每筆 trace 的合計，無論執行順序，數字一律為舊版 → 新版。

| 執行順序 | 端到端 | GPU 計算 | 提交與同步 |
| --- | ---: | ---: | ---: |
| 舊 → 新 | 50.31 → 92.40 | 12.25 → 12.16 | 21.97 → 52.48 |
| 新 → 舊 | 49.11 → 50.20 | 12.23 → 12.65 | 20.44 → 22.21 |
| 舊 → 新 | 58.61 → 49.55 | 11.79 → 11.90 | 26.53 → 21.91 |
| 新 → 舊 | 50.50 → 48.87 | 11.85 → 11.25 | 23.02 → 22.19 |

第一組端到端多 42.09 ms，其中提交與同步多 30.51 ms，Python 與繫結
殘差多 8.03 ms，H2D 多 3.68 ms，GPU 計算反而少 0.09 ms。第三組較慢的
是舊版。**該尖峰主要在主機提交與等待，並沒有多執行 kernel 或求解步驟**。
這不能進一步斷定是哪一個驅動、程序或排程事件造成。剖析工具本身有額外負擔，
這裡的時間只用來定位成本，不與無 profiler 的效能表混算。見
[八筆分解資料](https://github.com/Funtrollor/renewable-huber/blob/main/benchmarks/diagnostics/v100/nsight-reverse-order.json)。

## 測量規格

- 平台：Windows 11 build 26300、Ryzen 9 9900X（12 核 24 緒）、
  RTX 5070 Ti（WDDM、SM 120、驅動 621.01、CUDA runtime 12.9）；
  CPython 3.11.0、NumPy 2.4.6（OpenBLAS 0.3.31.188.0）、CuPy 14.2.0。
- CPU 測量可用全部 24 個邏輯處理器，全域 Rayon 池 24，未覆寫 BLAS、
  OpenMP 或 Rayon 執行緒環境變數。CUDA 測量只將**測試程序**限制在
  邏輯處理器 16，兩個版本和 CuPy 皆相同。這是這台主機的實驗設定；
  不變更函式庫、電源模式、驅動或其他應用程式，也不建議照抄處理器編號。
- 以相同資料依次呼叫 `partial_fit`，計時單位為完成整個資料流。
  cold 含模型與引擎建立，不含 CUDA context 啟動、資料產生及模型解構；
  兩版舊快取都在計時外清除。steady 重用暖機後的引擎，每次還原空狀態
  的成本不計。host 包含每批 H2D；device 預先載入相同 CuPy 陣列，
  原生透過 DLPack 讀入。兩種都同步結束才停止計時。
- 每個 shape 各有 float32、float64 與無懲罰、L1 四種組合；
  `max_iter=100`、`tol=1e-6`，不啟用可選精修或快速數學。
  兩版共用候選測試工具。先暖機 3 次，校準並凍結每區塊重複次數，
  再按 A/B、B/A 交錯取 9 組。區塊以每次呼叫的算術平均計，
  不使用離群值剔除或擇優重測。
- 原生相對 MAD 上限 CPU 5%、GPU 10%；新舊中位與配對時間比上限
  CPU 1.10、GPU 1.15。另需收斂、通過迭代檢查、不可慢於同組參考實作。
  完整規約見[固定主機政策](native-performance-policy.md)。

| 名稱 | 列數 × 特徵數（不含截距） | 每批上限 | seed |
| --- | ---: | ---: | ---: |
| latency | 4,096 × 16 | 4,096 | 42 |
| reference | 100,000 × 90 | 32,768 | 43 |
| wide | 16,384 × 256 | 4,096 | 44 |
| streaming | 1,000,000 × 32 | 65,536 | 45 |

## 從紀錄重算

[清單](https://github.com/Funtrollor/renewable-huber/blob/main/benchmarks/diagnostics/v100/manifest.json)
包括兩個完整版本 SHA、每份主機原檔與入庫資料的 SHA-256。合併後的
完整九輪樣本、取樣計畫與判定一起保存；Windows 的 CRLF 文字檔入庫時
正規化為 LF，取樣計畫原本就是 LF。逐輪與校準檔案只保留主機雜湊，
不包含本機應用程式名單或使用者路徑。較早或未完成的紀錄另見
[歷次實驗](https://github.com/Funtrollor/renewable-huber/blob/main/benchmarks/diagnostics/v100/prior-runs.json)。

在含開發依賴的儲存庫根目錄執行，不需 GPU：

```bash
python -m scripts.benchmarks.audit_release_evidence
python -m scripts.benchmarks.verify_release_evidence benchmarks/baselines/v100-windows-ryzen9900x-native-cpu-ab-cold --backend cpu --lifecycle cold --baseline-sha 835cdfd4c9ff86c9cf22c2d5116c49aeb5074330 --candidate-sha b7eadff179428e62f26aacd235b9b7c43615eb2f
```

第一行只驗證檔案與重算判定一致，會列出失敗項目，不代表效能通過。
第二行對指定組合要求嚴格通過；將前綴換為
`benchmarks/diagnostics/v100/v100-windows-ryzen9900x-native-cpu-ab-steady`
並改用 `--lifecycle steady`，應以非零狀態退出。是否適合升為基線還須
核對主機紀錄，不能只看退出碼。

## 在固定主機重做測量

分別為上述兩個修訂版建立隔離的 Python 環境，安裝各自同版的原生擴充套件。
從候選版根目錄執行，PowerShell 範例如下。每個組合使用新的輸出目錄。
GPU 親和性範例另需 psutil，請按實際主機選擇有效的邏輯處理器。
不同環境的結果不可替換既有基線。

```powershell
$pair = @(
  "--baseline-python", "C:\bench\base\.venv\Scripts\python.exe",
  "--baseline-repo", "C:\bench\base",
  "--candidate-python", (Resolve-Path ".\.venv\Scripts\python.exe").Path,
  "--candidate-repo", (Get-Location).Path,
  "--freeze-sample-repetitions", "--profile", "standard",
  "--penalty", "both", "--dtype", "both", "--operation", "partial-fit",
  "--rounds", "9", "--warmup", "3"
)
# 將 cold 改成 steady 後，依序執行另一組。不可與其他測試並行。
$life = "cold"
python -m scripts.benchmarks.run_interleaved_benchmark @pair --backend cpu --lifecycle $life --output-dir "build/replay-cpu-$life" --minimum-sample-seconds 1.15 --max-sample-repetitions 3072
python -c "import runpy,psutil; psutil.Process().cpu_affinity([16]); runpy.run_module('scripts.benchmarks.run_interleaved_benchmark',run_name='__main__')" @pair --backend gpu --lifecycle $life --output-dir "build/replay-gpu-$life" --minimum-sample-seconds 0.75 --max-sample-repetitions 1536
```

部署前另按[發布檢查清單](release-checklist.md)驗證實際產物及人工核准；
效能量測不會自動授權發布。
