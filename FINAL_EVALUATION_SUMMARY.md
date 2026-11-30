# RhythmFlow Final Evaluation Summary

本報告僅涵蓋 `542final/` 的 RhythmFlow。**New test** 指 2026-11-30 已完成並封存於 run 67022732 的模型推論；**Historical** 指 README 先前 validation / one-off 結果；**Audit re-aggregation** 僅重新讀取既有 CSV 計算 pooled/paired 統計。本次沒有啟動新 inference、訓練或 SLURM 作業。dataset-level 數值與 CIs 已對照當前 `summary.csv`；舊版報告部分 CI 有差異，以下使用當前檔案。

**Reviewer alerts：** retrieval query 使用超出文字的 GT dials；preview 的 2.0 s motion 被編為 1.8 s；Motorica preprocessing 的完全 held-out provenance 尚未證實。這些限制不應被「job completed」掩蓋，詳見 §5、§9。

## 1. Overall Progress

Generator / prior 的主要訓練與架構來自隊友先前工作；本次新增工作以 baseline implementation、test inference、分析及報告為主。README 的「Final evaluation not done」已被本次封存 test 結果更新，README 本身尚未同步修改。

- **Completed** — 五個資料集的 motion reconstruction、八組 skeleton transfer、keyframe baselines、LaFAN1 benchmark、Phi prompt ablations、retrieval、dial sweep、planner、beat-shaped noise、wrong-track controls、post-hoc retiming、bootstrap summary 和六段有聲 A/B。CPU/GPU smoke tests 均通過。修正 exact-caption retrieval 的優先順序後，重算 31 個 captions × 3 seeds，共 93 rows。最終 summary 有 6,580 rows。
- **Running or pending** — 四個已識別評估作業的最後保存 accounting 狀態皆為 COMPLETED，所有 stage logs 為 exit 0，且 final CSV/影片存在。本次即時 `squeue` 查詢逾時、`sacct` 無法連線 slurmdbd，因此不能重新確認帳號目前沒有其他 running/pending jobs。沒有觀察到未寫完的正式評估 stage。
- **Recovered setup issues** — Class filesystem 的 file quota 使初次 extraction 和 venv 安裝部分失敗，sandbox 也無法直接連 Slurm。已將完整資料與環境放在 compute nodes 可讀的 `$HOME`，透過授權的 Slurm 連線提交。這些 setup 問題與模型評估結果無關。
- **Skipped** — Small transformer、Stage-1-only / Motorica-trained generator 和 audio adapter 權重未隨封存提供。依指示排除獨立 audio adapter 與其重訓。All-feature audio injection、audio gradient optimization、hand-made action codes、matched diffusion、direct-dial fine-tuning、shift-equivariant architecture 和 physics constraint 均無本次正式 test 數值。DNO 有一個小型 inference diagnostic。
- **GPU allocation used** — 兩份作業各分配 1 GPU，實際 elapsed 合計 **1,184 秒 = 19m 44s = 0.329 GPU-hours**。包含載入、smoke、inference 和作業內的 CPU aggregation，屬於 allocation wall time。新增模型訓練 **0 GPU-hours**。此為四個已識別評估 jobs 的最後保存 accounting，非本次即時 accounting，也不代表 GPU kernel utilization。README 的歷史三階段訓練約 31 + 8 + 2 = **41 GPU-hours** 只屬估計，且涉及不同進度；整個專案歷史精確累計 GPU-hours 無足夠 accounting 可確認。

## 2. Code Changes

Git branch 為 `main`，`HEAD=d7166985db1eeffa9417817bd181715f71ac326c`，與本機 `origin/main` 比較為 0 ahead / 0 behind。評估改動留在 working tree，沒有新增 commit 或 push。

| Status | File | Change |
| --- | --- | --- |
| New | `experiments/eval_common.py` | Packed windows、paired noise、EMA checkpoint loading、Euler sampling、FK metrics、SLERP、CSV/JSON output |
| New | `experiments/eval_motion.py` | Action conditions、cross-skeleton transfer、naive retargeting、keyframes、NFE/time-shift diagnostics、LaFAN1 |
| New | `experiments/eval_prompt.py` | Phi bits、caption adherence、oracle、train-only retrieval、exact-caption refresh、guidance、dial sweep、planner |
| New | `experiments/eval_beats.py` | Beat-phase noise dose sweep、same-split track swap、synchronization/quality scores、phase shift、retiming |
| New | `experiments/eval_summary.py` | Sequence/track bootstrap、paired differences、transfer Spearman、Wasserstein、LaFAN1 aggregation |
| New | `experiments/eval_preview.py` | 從既有 archive 選取 WAV，產生 GIF/MP4，時基問題見 §9 |
| New | `experiments/eval_job.sh` | Single-GPU Slurm entry point、GPU smoke 和分階段 logs |
| Modified | `experiments/keyframes.py` | `run(..., noise=None)` 可注入共同初始 noise，原有呼叫維持預設採樣 |
| Modified | `src/language.py` | `Planner(..., index_path=...)` 支援指定 packed index，預設仍是 repo 原路徑 |
| New | `experiments/report_audit.py` | 僅讀 saved CSV、核對 hashes、重建本報告與 report-only pooled/paired CIs；不執行模型 |
| New | `FINAL_EVALUATION_SUMMARY.md` | 本次數值、protocol、限制及重現資料 |

Runtime artifacts 包括解出的 `weights/`、packed data、audio features、LaFAN1 BVHs、home venv、`.venv` 與 AIST++ audio symlinks、`results/` 和 Slurm logs。這些資料與產物均為未提交的 runtime files。語法、Pyflakes 和 `git diff --check` 已驗證。

## 3. Experimental Setup

### Checkpoints

| Artifact | Verified metadata |
| --- | --- |
| `weights/generator.pt` | 100,336,698 bytes，keys `args, bridge_curve, bridge_step, ema, step`。EMA inference，`step=254000`、`bridge_step=100000`、`bridge=true`、`exclude=[motorica]`。Stored `steps=400000` 為 Stage 1 target。 |
| `weights/prior.pt` | 37,695,550 bytes，keys `args, audio_stats, model, step`。Phi LoRA rank 16、`step=10000`、`codes=bridge_loo`、`exclude=[motorica]`，audio mean/std 各 35 維。 |
| `weights/Phi-4-mini-instruct/` | 本地 tokenizer 和兩個 model shards。Config 為 `Phi3ForCausalLM`、hidden size 3072、32 layers、24 heads、vocab 200064。Prior 載入 LoRA 與 action/audio heads。Planner 使用同一份 frozen base。 |

- **Generator SHA-256** — `ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445`
- **Prior SHA-256** — `63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf`
- Generator stored args 包含 hidden width 384、6 heads、8 blocks、FSQ `[4,4,4]`、action dropout .15、EMA .999、batch 32、LR 2e-4、warmup 2000、loss weights position/velocity/skate 為 5/10/2。Stored sampling steps 為 10，本次主評估用 5 Euler steps。Bridge curve 是 60 元素 float32，前三個查核位置 `[0], [1], [-1]` 為 `0, .15195365, 1`。
- Prior stored args 為 batch 8、accumulation 4、LR 2e-4、training asset path `data/models/Phi-4-mini-instruct`。本次使用封存的 `weights/` 路徑。兩份 stored args 的 data path 都是 `data/processed/unified`。Generator 的 out dir 為 `runs/sf_loo`，workers 4、checkpoint/validation interval 1000/2500、log interval **100**、keyframes 1、AMP 1、stored deadline 1795848073.0。Prior 的 out dir 為 `runs/lm_bridge_loo`，workers 4、checkpoint/validation interval 500/1000、val batches 20、stored deadline 1795907261.0。本次 audit 的實際 interpreter 為 Python **3.11.13**；`pyvenv.cfg` 宣告建立版本 3.11.5，先前 GPU log 未印出 Python minor version，不能以該宣告替代實際 runtime。PyTorch **2.6.0+cu124** 與 Transformers **5.24.1** 已核對。主作業的 GPU 是 Tesla V100-PCIE-16GB。

### Data, sample counts and seeds

| Dataset | Packed train / val / test / unused | Test motion windows | Caption windows | Beat seqs / own tracks / windows |
| --- | --- | --- | --- | --- |
| AIST++ | 952 / 20 / 20 / 371 | 40 | 20 | 20 / 10 / 68 |
| FineDance | 179 / 4 / 19 / 1 | 38 | 19 | 19 / 19 / 95 |
| Motorica | 102 / 5 / 14 / 0 | 28 | 14 | 11 / 11 / 55 |
| LaFAN1 | 61 / 3 / 13 / 0 | 26 | 13 | — |
| 100STYLE | 697 / 40 / 73 / 0 | 146 | 73 | — |
| Total | 1991 / 72 / 139 / 372 | 278 | 139 | 50 / 40 / 218 |

- 按目前 packed index 與 checkpoint `exclude=[motorica]`，可供 gradient training 的 eligible sequences 為 **1,889**：AIST++ 952、FineDance 179、LaFAN1 61、100STYLE 697；這是 eligible pool，不是每條已看過的訓練履歷。
- 主評估使用封存 `test`。Motion 每序列 2 個 deterministic stride-15 windows，prompt 每序列 1 個，都是 60 frames、30 fps。對應條件重用依 sequence/start/seed 產生的 Gaussian noise。Motion、caption 和 beat dose 使用 seeds 0/1/2。Transfer、guidance、NFE、LaFAN1、retiming 用 seed 0。Transfer target assignment RNG 為 111。Beat projector seed 為 0。三個主要生成條件使用各自的 3 seeds，並保留逐筆 source / donor metadata。
- LaFAN1 Subject 5 含 13 sequences、2,232 official window starts。Dial sweep 為 5 datasets × 2 `what` labels × 5 dials × 4 word levels × 3 seeds = 600 rows。Planner 為 2 手寫案例 × 2 windows × 2 conditions × 3 seeds = 24 rows。
- 音樂每序列使用 2–5 個連續的 60-frame windows。Wrong track 限同 dataset、同 split、不同 track ID，優先選有足夠 interior beats 的組合。FineDance 為 Street 9（含 1 條 `jiewu`）、Mix 4、Classic 3、Folk 3。Motorica 14 條 test 中 11 條進入音樂評估。AIST++ 有 10 個 own tracks，配對 bounce Δ 的有效樣本為 9 tracks。
- Motorica 封存 index 仍有 102 條標為 `train`。兩份 checkpoint args 與 retrieval pool 都排除 Motorica 訓練資料。舊 packed statistics、dials 和 bridge calibration 的完整來源尚未獨立考證，zero-shot claim 限於 checkpoint 設定與所測動作。
- README 的目標為至少 30 sequences/dataset。實際只有 100STYLE 達到，其他用全數可用 test 序列。原版 transfer 與 music CLI 預設可混用 `val+test`，歷史 log 不足以證明先前完全未接觸 test。這次各正式結果取 `test`，兩份 smoke 使用 `val`。

### Metrics and reporting

每段 2 s 有 4 個 FSQ codes、每個 code 64 選 1，名目容量最多 24 bits/clip = 12 bits/s，不含 skeleton、keyframes、text、audio 等條件成本；這不是已驗證的端到端壓縮率。推論使用封存 generator EMA、5 Euler steps、generator guidance=1，另測 guidance 2.5；GPU forward 使用 FP16 autocast。

Motion 的 joint error 為有效關節歐氏距離平均值，單位 cm，使用 window canonical coordinates。Code recovery 是 output 重編碼後與 source reference IDs 相同的比例。Foot skate 以 reference contact labels 遮罩 generated horizontal foot speed。Seam 和 whole-clip roughness 都用 joint-position second differences 相對於 real。Diversity 比較 seeds 1/2 各自與 seed 0 的 joint distance。Transfer 用五個 6 Hz low-pass kinematic dials 的 Spearman ρ。Prompt hit 是指定形容詞所對應的 bin 命中，bits/action 以 teacher-forced code cross-entropy 計算。Music locking 是由 beat-triggered signal average 取 peak-to-peak depth，另報 BAS、tempo power、self-similarity、foot skate、bounce size 和 code recovery。

表中 `estimate [low, high]` 是 **95% percentile bootstrap CI**，1,000 draws、seed 2026。一般先在 sequence 內平均，AIST++ music 主表以 track 為 cluster。LaFAN1 的 L2P/L2Q 以 windows 加權，NPSS 按 GT spectral power 加權，CI 仍以原始 source sequence 重抽。沒有區間的格為點估計，更多 per-dataset、family、condition 和 paired CIs 見最終 CSV。`—` 代表缺值或不適用。

## 4. Latent Action and Motion Generation Results

### Free generation with reference actions

**Mean joint error (cm)**。Correct 和 wrong 使用真實 motion 編出的 4 個 codes，wrong donor 為同 dataset 的不同序列。None 使用 generator 的 null-action path。

| Dataset | Correct | Wrong | None | Correct − None |
| --- | --- | --- | --- | --- |
| AIST++ | 19.80 [17.34, 22.66] | 38.97 [27.27, 53.38] | 34.02 [26.50, 44.88] | -14.22 [-22.11, -8.54] |
| FineDance | 18.15 [15.99, 20.76] | 34.73 [28.74, 41.62] | 28.49 [24.26, 33.24] | -10.34 [-13.64, -7.61] |
| Motorica | 20.30 [18.61, 22.06] | 37.47 [32.45, 42.90] | 32.58 [27.95, 37.55] | -12.27 [-15.84, -9.05] |
| LaFAN1 | 27.16 [23.86, 30.13] | 124.17 [98.43, 154.64] | 97.98 [85.18, 111.80] | -70.82 [-84.40, -59.19] |
| 100STYLE | 15.62 [14.33, 16.99] | 84.61 [76.82, 92.35] | 70.97 [63.80, 77.92] | -55.35 [-61.67, -49.25] |

C/W/N 代表 correct/wrong/none。Coverage 計算的是 reference code IDs，recovery 以原始 reference clip 為比較對象，wrong recovery 因此不是對 donor 的忠實度。Raw dial Wasserstein distances 也已匯出。

| Dataset | Code recovery % C/W/N | Acceleration × C/W/N | Contact skate cm/s C/W/N | Seed diversity cm C/W/N | Correct code coverage / 64 |
| --- | --- | --- | --- | --- | --- |
| AIST++ | 69.0 / 8.8 / 6.2 | 1.65 / 1.62 / 1.82 | 36.01 / 34.70 / 29.33 | 15.21 / 14.48 / 20.54 | 42 |
| FineDance | 64.9 / 2.4 / 4.8 | 1.10 / 1.17 / 1.08 | 24.12 / 29.26 / 15.20 | 11.78 / 11.14 / 14.44 | 48 |
| Motorica | 61.0 / 2.1 / 3.6 | 0.86 / 0.84 / 0.73 | 30.07 / 30.38 / 17.52 | 13.03 / 12.80 / 15.05 | 45 |
| LaFAN1 | 73.1 / 4.5 / 2.6 | 1.20 / 1.16 / 0.80 | 121.14 / 105.39 / 38.73 | 19.92 / 18.93 / 34.65 | 42 |
| 100STYLE | 76.8 / 3.6 / 3.3 | 4.24 / 11.92 / 5.73 | 61.58 / 68.39 / 31.81 | 12.05 / 12.10 / 35.10 | 54 |

### Cross-skeleton transfer

下表為五個 dial ρ 的 arithmetic mean，各 dial 的 CI 亦保留。Same body 在來源骨架重播相同 codes。Naive retarget 用完整 source local rotations，依 joint name 映射、以腿長比例縮放 root，能保留大量原始動作資訊。

| Source → Target | Windows | Correct | Wrong | None | Same body | Naive retarget |
| --- | --- | --- | --- | --- | --- | --- |
| AIST++ → FineDance | 40 | 0.419 | 0.280 | 0.044 | 0.505 | 0.997 |
| FineDance → AIST++ | 38 | 0.382 | 0.135 | 0.071 | 0.427 | 0.995 |
| 100STYLE → LaFAN1 | 146 | 0.452 | -0.117 | -0.055 | 0.542 | 0.922 |
| AIST++ → Motorica | 40 | 0.346 | 0.171 | -0.021 | 0.505 | 0.979 |
| FineDance → Motorica | 38 | 0.315 | 0.097 | 0.008 | 0.427 | 0.979 |
| Motorica → AIST++ | 28 | 0.306 | -0.078 | 0.045 | 0.274 | 0.986 |
| Motorica → FineDance | 28 | 0.385 | 0.027 | 0.124 | 0.274 | 0.978 |
| Motorica → Motorica | 28 | 0.276 | -0.029 | -0.022 | 0.274 | 0.996 |

**Correct actions by dial**。其餘四種條件的 per-dial CIs 在 `summary.csv` 的 `table=transfer`。

| Source → Target | Energy ρ | Travel ρ | Level ρ | Reach ρ | Upper/lower ρ |
| --- | --- | --- | --- | --- | --- |
| AIST++ → FineDance | 0.17 [-0.08, 0.39] | 0.77 [0.51, 0.90] | 0.45 [0.07, 0.72] | 0.46 [0.13, 0.72] | 0.24 [-0.30, 0.66] |
| FineDance → AIST++ | 0.19 [-0.20, 0.48] | 0.70 [0.51, 0.84] | 0.53 [0.24, 0.77] | 0.46 [0.18, 0.68] | 0.04 [-0.27, 0.35] |
| 100STYLE → LaFAN1 | 0.54 [0.36, 0.69] | 0.91 [0.87, 0.93] | 0.59 [0.41, 0.71] | 0.08 [-0.12, 0.26] | 0.14 [-0.04, 0.31] |
| AIST++ → Motorica | 0.02 [-0.37, 0.32] | 0.77 [0.46, 0.90] | 0.56 [0.19, 0.80] | 0.03 [-0.30, 0.35] | 0.34 [0.04, 0.59] |
| FineDance → Motorica | -0.00 [-0.42, 0.38] | 0.69 [0.54, 0.82] | 0.58 [0.34, 0.73] | 0.35 [-0.05, 0.70] | -0.05 [-0.42, 0.32] |
| Motorica → AIST++ | 0.34 [0.02, 0.61] | 0.76 [0.47, 0.89] | 0.50 [0.13, 0.76] | -0.20 [-0.51, 0.13] | 0.13 [-0.44, 0.59] |
| Motorica → FineDance | 0.26 [-0.16, 0.59] | 0.85 [0.60, 0.96] | 0.50 [0.08, 0.78] | 0.01 [-0.32, 0.31] | 0.30 [-0.18, 0.63] |
| Motorica → Motorica | -0.04 [-0.39, 0.33] | 0.75 [0.50, 0.88] | 0.59 [0.24, 0.77] | 0.10 [-0.24, 0.50] | -0.01 [-0.42, 0.40] |

Correct 的 mean ρ 在八組皆高於 None 和 Wrong。AIST++ → FineDance 的 Wrong 仍有 **0.280**，顯示單次 donor 規則會保留部分分布相關性。Motorica → Motorica 是同 dataset 的不同 body assignment 診斷，28 個 pairs 中 2 個重用了來源序列。Travel ρ 約 **0.69–0.91**，Reach 和 Upper/lower 的 CI 常跨 0。無 paired cross-body ground truth，相關性支持部分運動屬性的轉移。

### Keyframes and sampling

首尾各 2 frames、無 action codes。Bridge、SLERP、pin、condition 共用 278 windows。Guide 和 DNO 各只有每 dataset 1 條 window、seed 0，DNO 用 10 次迭代。Pin/condition 在同一 bridge-trained checkpoint 上改採普通 Gaussian path，屬 sampler diagnostic。

| Dataset | Method | Landing cm | Seam × | Whole-clip accel. × | Joint error cm |
| --- | --- | --- | --- | --- | --- |
| AIST++ | bridge | 0.00 | 1.76 [1.07, 2.80] | 1.13 | 14.98 |
| AIST++ | slerp | 0.00 | 0.83 [0.69, 1.01] | 0.12 | 18.16 |
| AIST++ | pin | 0.00 | 351.65 [126.61, 679.68] | 53.52 | 78.46 |
| AIST++ | condition | 55.35 | 362.10 [126.77, 695.89] | 53.53 | 81.13 |
| AIST++ | guide | 0.00 | 29.24 | 7.84 | 46.69 |
| AIST++ | dno | 0.00 | 16.43 | 5.65 | 39.02 |
| FineDance | bridge | 0.00 | 1.59 [1.28, 1.90] | 1.00 | 11.06 |
| FineDance | slerp | 0.00 | 1.10 [0.89, 1.35] | 0.17 | 14.08 |
| FineDance | pin | 0.00 | 198.07 [144.14, 253.60] | 34.36 | 57.71 |
| FineDance | condition | 41.20 | 205.26 [149.69, 266.18] | 35.06 | 59.89 |
| FineDance | guide | 0.00 | 275.75 | 33.77 | 56.67 |
| FineDance | dno | 0.00 | 168.06 | 27.42 | 52.13 |
| Motorica | bridge | 0.00 | 1.61 [1.34, 1.92] | 0.85 | 14.66 |
| Motorica | slerp | 0.00 | 0.69 [0.61, 0.77] | 0.11 | 17.29 |
| Motorica | pin | 0.00 | 117.64 [89.71, 150.77] | 22.79 | 59.78 |
| Motorica | condition | 41.42 | 122.31 [94.50, 155.95] | 23.39 | 62.16 |
| Motorica | guide | 0.00 | 74.27 | 13.27 | 62.77 |
| Motorica | dno | 0.00 | 34.20 | 8.00 | 50.47 |
| LaFAN1 | bridge | 0.00 | 1.84 [1.62, 2.06] | 1.27 | 15.43 |
| LaFAN1 | slerp | 0.00 | 1.31 [1.15, 1.50] | 0.21 | 31.70 |
| LaFAN1 | pin | 0.00 | 140.80 [117.48, 165.76] | 27.30 | 136.81 |
| LaFAN1 | condition | 83.53 | 153.18 [124.24, 180.60] | 29.51 | 144.11 |
| LaFAN1 | guide | 0.00 | 96.78 | 22.66 | 119.23 |
| LaFAN1 | dno | 0.00 | 52.77 | 14.57 | 101.79 |
| 100STYLE | bridge | 0.00 | 5.89 [3.32, 8.99] | 4.27 | 7.17 |
| 100STYLE | slerp | 0.00 | 1.34 [1.27, 1.40] | 0.20 | 17.82 |
| 100STYLE | pin | 0.00 | 1332.81 [616.46, 2144.33] | 249.69 | 89.21 |
| 100STYLE | condition | 46.73 | 1358.89 [626.96, 2161.16] | 252.11 | 92.55 |
| 100STYLE | guide | 0.00 | 174.27 | 29.65 | 125.76 |
| 100STYLE | dno | 0.00 | 57.99 | 13.62 | 122.31 |

Bridge 測試端點全數為 **0 cm**。SLERP seam 與 whole-clip acceleration 較低，且所有資料集的 mean joint error 都較高。SLERP − bridge 的 paired error 差依表順序為 **3.18 [1.64, 5.01]**、**3.03 [1.73, 4.78]**、**2.63 [0.85, 4.55]**、**16.26 [11.52, 21.09]**、**10.65 [8.41, 12.99]** cm。Pin/condition 的數值遠高於 Historical，說明已訓練 bridge 的模型對初始化和 velocity scaling 敏感。無 Stage-1-only checkpoint 的 matched retraining comparison。

NFE diagnostic 只取各 dataset 第一批 16 windows，seed 0。NFE 欄為 joint error cm。Shift 欄為 circularly shifted output mismatch / independent-noise mismatch。

| Dataset | NFE 2 | NFE 5 | NFE 10 | Shift 15 | Shift 30 |
| --- | --- | --- | --- | --- | --- |
| AIST++ | 21.35 | 22.93 | 24.43 | 0.829 [0.671, 0.956] | 0.863 [0.689, 0.994] |
| FineDance | 18.37 | 19.63 | 20.49 | 0.692 [0.609, 0.799] | 0.668 [0.590, 0.781] |
| Motorica | 19.62 | 21.26 | 22.22 | 0.732 [0.660, 0.818] | 0.798 [0.673, 0.900] |
| LaFAN1 | 25.38 | 26.63 | 27.86 | 0.882 [0.770, 1.018] | 0.962 [0.829, 1.114] |
| 100STYLE | 18.31 | 20.13 | 21.30 | 1.385 [1.058, 1.791] | 1.549 [1.185, 1.951] |

### LaFAN1 benchmark

以官方 Subject 5 starts（65-frame eligibility、stride 40），模型取 60 frames、10 past frames 與單一 future goal。Normalization 取 subjects 1–4 的 50-frame/20-stride windows，用 raw BVHs 還原 floor offset，以最後 seed frame 轉到 +X。每 gap 2,232 windows，三種 methods 共 26,784 rows。本次直接比對保存的 SLERP / zero-velocity 點估計與 Ubisoft `evaluate_test.py` 的官方 assertion ranges，**24/24** 項通過；沒有重新執行官方完整資料處理 pipeline。 [Ubisoft protocol](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/evaluate.py) · [Ubisoft expected ranges](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/evaluate_test.py)

| Gap (frames) | Method | L2P | L2Q | NPSS |
| --- | --- | --- | --- | --- |
| 5 | zero_velocity | 1.523 [1.329, 1.761] | 0.563 [0.511, 0.624] | 0.0053 [0.0043, 0.0064] |
| 5 | slerp | 0.373 [0.320, 0.431] | 0.219 [0.193, 0.250] | 0.0023 [0.0018, 0.0029] |
| 5 | bridge | 0.350 [0.316, 0.390] | 0.205 [0.180, 0.232] | 0.0024 [0.0019, 0.0030] |
| 15 | zero_velocity | 3.694 [3.221, 4.319] | 1.097 [0.999, 1.199] | 0.0522 [0.0423, 0.0638] |
| 15 | slerp | 1.249 [1.112, 1.423] | 0.617 [0.549, 0.700] | 0.0391 [0.0303, 0.0487] |
| 15 | bridge | 0.814 [0.713, 0.918] | 0.458 [0.399, 0.514] | 0.0314 [0.0236, 0.0398] |
| 30 | zero_velocity | 6.600 [5.646, 7.836] | 1.506 [1.388, 1.648] | 0.2318 [0.1906, 0.2795] |
| 30 | slerp | 2.316 [2.088, 2.589] | 0.976 [0.877, 1.095] | 0.2013 [0.1586, 0.2498] |
| 30 | bridge | 1.522 [1.381, 1.647] | 0.756 [0.681, 0.835] | 0.1586 [0.1221, 0.1911] |
| 45 | zero_velocity | 9.329 [7.919, 11.218] | 1.813 [1.669, 1.984] | 0.4918 [0.4117, 0.5883] |
| 45 | slerp | 3.447 [3.045, 4.047] | 1.246 [1.119, 1.401] | 0.4493 [0.3722, 0.5475] |
| 45 | bridge | 2.297 [2.107, 2.501] | 1.046 [0.947, 1.141] | 0.3838 [0.3056, 0.4716] |

## 5. Prompt Conditioning Results

### Caption adherence and bits

`phi_no_text` 仍由 prior 抽 latent actions，與 §4 generator 的 `none` null-action path 不同。以下 retrieval 名稱沿用 CSV；其 GT-query 限制見下方 audit finding。

Pooled hit rate (%) 按有效 sequence 等權。只計入 caption 明確要求該 dial 的 windows。Energy/Travel/Level/Reach/Upper-lower 分母依序為 **100/103/99/103/111 sequences**，每個生成條件三個 seeds。Real captions 由 real descriptors 建構，因此 real hit 是 calibration sanity check。

| Condition | Energy | Travel | Level | Reach | Upper/lower |
| --- | --- | --- | --- | --- | --- |
| real | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| phi_no_text | 31.7 [25.0, 38.7] | 23.6 [18.8, 28.8] | 13.8 [9.8, 18.2] | 36.6 [30.4, 43.7] | 30.6 [25.2, 36.3] |
| phi_text | 49.7 [41.3, 58.3] | 69.6 [63.4, 76.1] | 33.7 [28.3, 39.7] | 37.5 [31.4, 44.7] | 40.8 [34.8, 47.1] |
| oracle | 45.3 [37.3, 54.7] | 72.2 [64.7, 79.6] | 35.7 [28.6, 42.8] | 40.8 [33.3, 48.6] | 39.6 [33.0, 45.9] |
| retrieval | 45.0 [36.7, 54.0] | 67.3 [59.5, 75.4] | 29.0 [23.6, 35.0] | 40.1 [33.0, 48.5] | 39.6 [33.3, 45.6] |

**Dataset-level hit rate (%)**。各格 CI 見 `summary.csv`。

| Dataset | Condition | Energy | Travel | Level | Reach | Upper/lower |
| --- | --- | --- | --- | --- | --- | --- |
| AIST++ | phi_no_text | 0.0 | 16.7 | 19.4 | 53.3 | 20.5 |
| AIST++ | phi_text | 20.8 | 50.0 | 38.9 | 56.7 | 28.2 |
| AIST++ | oracle | 16.7 | 38.1 | 22.2 | 50.0 | 33.3 |
| AIST++ | retrieval | 20.8 | 33.3 | 30.6 | 40.0 | 17.9 |
| FineDance | phi_no_text | 33.3 | 28.6 | 15.2 | 8.9 | 28.2 |
| FineDance | phi_text | 33.3 | 66.7 | 54.5 | 13.3 | 41.0 |
| FineDance | oracle | 33.3 | 64.3 | 45.5 | 15.6 | 46.2 |
| FineDance | retrieval | 30.3 | 71.4 | 24.2 | 11.1 | 38.5 |
| Motorica | phi_no_text | 0.0 | 11.1 | 0.0 | 6.7 | 33.3 |
| Motorica | phi_text | 9.1 | 44.4 | 4.2 | 20.0 | 45.5 |
| Motorica | oracle | 15.2 | 55.6 | 4.2 | 13.3 | 30.3 |
| Motorica | retrieval | 9.1 | 50.0 | 0.0 | 13.3 | 45.5 |
| LaFAN1 | phi_no_text | 16.7 | 45.5 | 18.2 | 44.4 | 33.3 |
| LaFAN1 | phi_text | 27.8 | 66.7 | 45.5 | 33.3 | 25.9 |
| LaFAN1 | oracle | 11.1 | 72.7 | 39.4 | 44.4 | 33.3 |
| LaFAN1 | retrieval | 0.0 | 72.7 | 39.4 | 44.4 | 37.0 |
| 100STYLE | phi_no_text | 48.2 | 21.3 | 13.5 | 41.7 | 32.3 |
| 100STYLE | phi_text | 71.4 | 78.2 | 30.4 | 42.2 | 44.6 |
| 100STYLE | oracle | 65.5 | 83.9 | 40.4 | 46.9 | 42.1 |
| 100STYLE | retrieval | 66.7 | 75.3 | 31.6 | 48.4 | 43.6 |

Retrieval 只搜索 training pool，exact caption 優先，再依同 `what`、同 dataset、pooled training 順序 fallback。最終 **54 exact / 7 same what / 73 same dataset / 5 pooled**，100STYLE 的 73 windows 全為 same-dataset fallback。Oracle 使用 `codes_bridge_loo.npy` 裡與真實 caption 對齊的 codes。Oracle 衡量實際 decoder 回放，可能因量化或生成隨機性低於 Phi。

**Audit finding — retrieval 不是純文字 baseline。** `Captions.retrieve()` 使用 `q = self.data.pct[row]`，即測試動作的連續 ground-truth dials，來排序 training donors；exact-caption 檢查也包含五個 bins，甚至包含 caption 未明說的中間區間。因此 donor pool 雖無 test motion，query 仍含超出文字的 oracle 資訊。表中數字保留原 `retrieval` 名稱，但論文應標成 **GT-dial-informed train retrieval**；公平的 text-only retrieval 仍未完成，不能據此主張 Phi 勝過或等同純文字 retrieval。

**Bits/action**。Text-only 和 no-text 同樣關掉 audio/previous action inputs。Other modes 依已存在資訊打開條件。Audio available 為 50 sequences，previous action available 為 135。所有 modes 在 window 內使用 teacher forcing。 `text_only − no_text` 為 **-0.801 [-0.928, -0.670]** bits/action。50 條有音樂序列中，`all − text_previous` 為 **-0.023 [-0.056, 0.008]**。

| Subset | no_text | music_only | previous_only | text_only | text_previous | all |
| --- | --- | --- | --- | --- | --- | --- |
| AIST++ | 5.410 | 4.926 | 4.942 | 4.437 | 4.309 | 4.312 |
| FineDance | 5.405 | 4.784 | 5.158 | 4.271 | 4.257 | 4.226 |
| Motorica | 5.738 | 5.306 | 5.515 | 4.735 | 4.768 | 4.723 |
| LaFAN1 | 4.717 | 4.717 | 4.798 | 4.066 | 4.047 | 4.047 |
| 100STYLE | 4.105 | 4.105 | 3.219 | 3.450 | 3.084 | 3.084 |
| Pooled | 4.692 [4.507, 4.873] | 4.494 [4.343, 4.634] | 4.111 [3.857, 4.362] | 3.891 [3.672, 4.101] | 3.680 [3.460, 3.897] | 3.672 [3.458, 3.881] |
| Audio available | 5.458 [5.168, 5.746] | 4.907 [4.684, 5.127] | 5.164 [4.774, 5.551] | 4.414 [4.116, 4.703] | 4.377 [4.063, 4.681] | 4.354 [4.058, 4.645] |

**Audit re-aggregation:** 在 audio-available subset，`music_only − no_text` = **-0.551 [-0.703, -0.400]** bits/action。因此不能將「已有 text + previous 時的邊際增益不顯著」寫成「audio 完全無資訊」。

### Guidance, dial sweep and planner

Guidance 固定兩個既有 strength settings，只比較相同 seed 0。Both guidance 對 level 的配對改善 **16.2 [5.1, 28.3] pp**，travel **6.8 [-2.9, 16.5] pp**，reach **1.0 [-6.8, 8.7] pp**。這是探索性對照。

| Condition at seed 0 | Energy | Travel | Level | Reach | Upper/lower |
| --- | --- | --- | --- | --- | --- |
| phi_text | 50.0 [40.0, 60.0] | 72.8 [64.1, 81.6] | 27.3 [19.2, 35.4] | 38.8 [30.1, 49.5] | 39.6 [30.6, 48.6] |
| text_guidance_3 | 52.0 [42.0, 62.0] | 70.9 [62.1, 79.6] | 35.4 [26.3, 44.4] | 40.8 [32.0, 50.5] | 44.1 [35.1, 53.2] |
| action_guidance_2.5 | 49.0 [40.0, 59.0] | 72.8 [65.0, 81.6] | 36.4 [27.3, 45.5] | 42.7 [34.0, 52.4] | 41.4 [32.4, 50.5] |
| both_guidance | 52.0 [43.0, 62.0] | 79.6 [71.8, 87.4] | 43.4 [33.3, 52.5] | 39.8 [31.1, 49.5] | 44.1 [35.1, 53.2] |

Counterfactual sweeps 每 dataset 只有 2 個 `what` groups。ρ 是 requested ordinal level 與 measured percentile 的相關性，與 exact wording hit rate 不同。以下列當前 summary.csv 的估計與 CI；僅兩個 sequence clusters，CI 對單一案例非常敏感，不能視為可靠的 population uncertainty。退化 CI 只代表這批 clusters 重抽後不變，不表示真實命中率沒有不確定性。

| Dataset | Energy ρ | Travel ρ | Level ρ | Reach ρ | Upper/lower ρ |
| --- | --- | --- | --- | --- | --- |
| AIST++ | 0.63 [0.50, 0.83] | 0.83 [0.78, 0.90] | 0.74 [0.63, 0.93] | 0.71 [0.68, 0.71] | -0.04 [-0.04, -0.01] |
| FineDance | 0.50 [0.37, 0.72] | 0.90 [0.88, 0.91] | 0.67 [0.65, 0.73] | 0.59 [0.50, 0.78] | 0.33 [0.22, 0.58] |
| Motorica | 0.35 [0.19, 0.48] | 0.89 [0.86, 0.91] | 0.59 [0.59, 0.66] | 0.13 [0.02, 0.36] | 0.32 [0.30, 0.37] |
| LaFAN1 | 0.48 [0.28, 0.69] | 0.91 [0.89, 0.93] | 0.85 [0.73, 0.93] | -0.08 [-0.39, 0.10] | 0.29 [0.10, 0.47] |
| 100STYLE | 0.60 [0.52, 0.74] | 0.92 [0.92, 0.93] | 0.11 [0.09, 0.35] | 0.22 [0.21, 0.34] | 0.45 [0.44, 0.67] |

| Dataset | Energy hit % | Travel hit % | Level hit % | Reach hit % | Upper/lower hit % |
| --- | --- | --- | --- | --- | --- |
| AIST++ | 25.0 [16.7, 33.3] | 37.5 [33.3, 41.7] | 41.7 [33.3, 50.0] | 12.5 [8.3, 16.7] | 16.7 [16.7, 16.7] |
| FineDance | 12.5 [8.3, 16.7] | 45.8 [41.7, 50.0] | 37.5 [33.3, 41.7] | 4.2 [0.0, 8.3] | 29.2 [25.0, 33.3] |
| Motorica | 20.8 [16.7, 25.0] | 41.7 [33.3, 50.0] | 37.5 [33.3, 41.7] | 4.2 [0.0, 8.3] | 29.2 [25.0, 33.3] |
| LaFAN1 | 29.2 [25.0, 33.3] | 50.0 [41.7, 58.3] | 50.0 [41.7, 58.3] | 25.0 [16.7, 33.3] | 25.0 [25.0, 25.0] |
| 100STYLE | 37.5 [25.0, 50.0] | 66.7 [58.3, 75.0] | 16.7 [16.7, 16.7] | 25.0 [16.7, 33.3] | 33.3 [25.0, 41.7] |

| Planner condition | AIST++ travel hits | LaFAN1 level hits | Fallbacks |
| --- | --- | --- | --- |
| Direct free-form text | 0/6 | 0/6 | — |
| Generated captions | 4/6 | 2/6 | 0/12 |

Planner 有一個 window 從預期的 house dance 寫成 running；只有兩個手寫案例，足以示範流程。探索性的 train-only five-dial nearest-centroid label proxy 對 139 條中 61 條支持 exact `what`。Real 僅 **5/61**，no-text、Phi、oracle、retrieval 為 **0/183、0/183、3/183、0/183**，不宜作 genre/action accuracy 的證據。

**Bottleneck.** Phi − no text 的 paired hit gains：energy **18.0 [11.0, 25.0] pp**, travel **46.0 [37.9, 53.7] pp**, level **19.9 [14.1, 25.6] pp**, reach **1.0 [-3.6, 5.8] pp**, updown **10.2 [3.6, 16.5] pp**. Oracle − Phi：reach **3.2 [-2.3, 9.1] pp**, travel **2.6 [-4.5, 10.4] pp**, level **2.0 [-6.1, 9.4] pp**. Oracle decoder replay 仍有明顯誤差，與 latent representation / generator 聯合路徑瓶頸一致；不能拆分 FSQ、encoder 與 generator 的責任。CI 跨 0 不等於已證明兩者等效，也不能證明 prior 已沒有改進空間。Oracle 是 replay diagnostic，不是嚴格的 performance upper bound。

## 6. Music and Beat Conditioning Results

Reference actions 從 real clip 讀入且在所有條件固定。初始 noise 是 `sqrt(1-a²) * epsilon + a * sound`，`sound` 取 normalized beat-phase sine/cosine 投影。`a=0.1/0.2/0.3` 是 amplitude coefficients。表中 **Δ = own-track lock − wrong-track lock**，所以 wrong-track conditioning 的預期方向為負。Bounce own/wrong 的 marginal estimates 可因有效 beats 的 missingness 使用不同 cluster 子集，Δ 使用有成對數值的 rows。Accel. 為相對真實加速度，Recovery 為原始 codes 的重編碼相符率。Real 和 shifted-real 各一次，retiming 用 seed 0。其餘條件三 seeds。

| Subset | Condition | Bounce own / wrong | Bounce Δ | Foot Δ | Body Δ | Accel. × | Recovery % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AIST++ | real | 1.60 / 0.92 | 0.88 [0.29, 1.50] | 0.70 | 0.79 | 1.00 [1.00, 1.00] | 100.0 |
| AIST++ | ordinary | 1.05 / 1.06 | 0.02 [-0.17, 0.23] | -0.03 | -0.09 | 1.72 [0.64, 3.41] | 71.2 |
| AIST++ | beat_own_0.1 | 1.09 / 1.12 | 0.01 [-0.16, 0.16] | -0.01 | -0.11 | 1.81 [0.65, 3.44] | 71.0 |
| AIST++ | beat_wrong_0.1 | 1.08 / 1.13 | -0.02 [-0.20, 0.20] | -0.03 | -0.09 | 1.83 [0.66, 3.50] | 71.5 |
| AIST++ | beat_own_0.2 | 1.23 / 1.18 | 0.09 [-0.06, 0.22] | 0.03 | -0.06 | 2.19 [0.76, 4.23] | 70.8 |
| AIST++ | beat_wrong_0.2 | 1.09 / 1.36 | -0.25 [-0.42, -0.03] | -0.09 | -0.10 | 2.19 [0.74, 4.18] | 71.9 |
| AIST++ | beat_own_0.3 | 1.47 / 1.20 | 0.30 [0.17, 0.43] | 0.12 | 0.03 | 2.85 [0.92, 5.60] | 70.9 |
| AIST++ | beat_wrong_0.3 | 1.06 / 1.60 | -0.53 [-0.77, -0.24] | -0.18 | -0.19 | 2.88 [0.92, 5.66] | 70.7 |
| AIST++ | real_phase_shift_wrong | 0.79 / 1.70 | -0.78 [-1.04, -0.49] | -0.54 | -0.31 | 1.00 [0.98, 1.03] | 76.2 |
| AIST++ | retime_own | 1.00 / 1.08 | -0.07 [-0.30, 0.18] | 0.01 | 0.08 | 1.34 [0.58, 2.28] | 60.9 |
| AIST++ | retime_wrong | 1.09 / 0.99 | 0.06 [-0.12, 0.27] | -0.04 | -0.28 | 1.34 [0.58, 2.41] | 66.5 |
| FineDance all | real | 0.80 / 0.75 | 0.05 [-0.17, 0.28] | 0.19 | 0.24 | 1.00 [1.00, 1.00] | 100.0 |
| FineDance all | ordinary | 0.79 / 0.79 | -0.00 [-0.15, 0.12] | 0.05 | 0.02 | 2.37 [0.94, 4.77] | 65.0 |
| FineDance all | beat_own_0.1 | 0.90 / 0.80 | 0.10 [-0.05, 0.23] | 0.06 | -0.00 | 2.51 [0.96, 5.15] | 65.4 |
| FineDance all | beat_wrong_0.1 | 0.81 / 0.92 | -0.11 [-0.27, 0.04] | 0.05 | 0.03 | 2.54 [0.99, 5.14] | 65.2 |
| FineDance all | beat_own_0.2 | 1.21 / 0.82 | 0.39 [0.24, 0.54] | 0.12 | -0.00 | 3.13 [1.17, 6.51] | 67.6 |
| FineDance all | beat_wrong_0.2 | 0.86 / 1.21 | -0.35 [-0.50, -0.20] | 0.01 | 0.04 | 3.13 [1.13, 6.50] | 65.8 |
| FineDance all | beat_own_0.3 | 1.56 / 0.84 | 0.72 [0.56, 0.86] | 0.20 | 0.04 | 4.30 [1.52, 8.74] | 69.6 |
| FineDance all | beat_wrong_0.3 | 0.91 / 1.52 | -0.61 [-0.78, -0.43] | -0.04 | -0.00 | 4.31 [1.46, 9.21] | 67.0 |
| FineDance all | real_phase_shift_wrong | 0.74 / 1.11 | -0.37 [-0.57, -0.19] | 0.13 | 0.11 | 1.00 [0.99, 1.02] | 70.8 |
| FineDance all | retime_own | 0.74 / 0.75 | -0.02 [-0.19, 0.15] | 0.03 | 0.19 | 2.44 [0.83, 5.02] | 56.8 |
| FineDance all | retime_wrong | 0.79 / 0.81 | -0.01 [-0.18, 0.13] | -0.09 | -0.22 | 2.36 [0.87, 4.96] | 58.7 |
| FineDance street | real | 1.08 / 0.86 | 0.23 [-0.17, 0.63] | 0.36 | 0.33 | 1.00 [1.00, 1.00] | 100.0 |
| FineDance street | ordinary | 0.80 / 0.79 | 0.00 [-0.20, 0.18] | 0.06 | -0.06 | 0.87 [0.58, 1.25] | 66.5 |
| FineDance street | beat_own_0.1 | 0.91 / 0.81 | 0.10 [-0.09, 0.26] | 0.06 | -0.08 | 0.91 [0.61, 1.28] | 65.9 |
| FineDance street | beat_wrong_0.1 | 0.81 / 0.93 | -0.12 [-0.36, 0.11] | 0.05 | -0.03 | 0.91 [0.59, 1.30] | 66.7 |
| FineDance street | beat_own_0.2 | 1.22 / 0.81 | 0.41 [0.23, 0.59] | 0.12 | -0.09 | 1.08 [0.71, 1.46] | 67.8 |
| FineDance street | beat_wrong_0.2 | 0.83 / 1.27 | -0.44 [-0.65, -0.26] | 0.06 | -0.00 | 1.09 [0.72, 1.60] | 66.5 |
| FineDance street | beat_own_0.3 | 1.57 / 0.85 | 0.72 [0.52, 0.93] | 0.21 | -0.02 | 1.41 [0.95, 1.95] | 69.1 |
| FineDance street | beat_wrong_0.3 | 0.87 / 1.61 | -0.74 [-0.92, -0.58] | 0.00 | 0.02 | 1.45 [0.90, 2.30] | 67.2 |
| FineDance street | real_phase_shift_wrong | 0.93 / 1.28 | -0.35 [-0.64, 0.00] | 0.15 | 0.16 | 1.00 [1.00, 1.01] | 73.9 |
| FineDance street | retime_own | 0.74 / 0.79 | -0.04 [-0.35, 0.19] | 0.04 | 0.11 | 0.76 [0.51, 1.06] | 58.3 |
| FineDance street | retime_wrong | 0.77 / 0.80 | -0.03 [-0.21, 0.14] | -0.04 | -0.22 | 0.76 [0.51, 1.07] | 60.6 |
| Motorica | real | 0.95 / 1.03 | -0.08 [-0.37, 0.28] | 0.15 | -0.03 | 1.00 [1.00, 1.00] | 100.0 |
| Motorica | ordinary | 0.81 / 0.82 | -0.02 [-0.12, 0.14] | -0.06 | -0.08 | 0.95 [0.75, 1.18] | 60.2 |
| Motorica | beat_own_0.1 | 1.05 / 0.82 | 0.23 [0.07, 0.40] | -0.04 | -0.05 | 1.03 [0.80, 1.30] | 60.9 |
| Motorica | beat_wrong_0.1 | 0.83 / 1.06 | -0.22 [-0.42, -0.02] | -0.07 | -0.11 | 1.02 [0.79, 1.32] | 61.5 |
| Motorica | beat_own_0.2 | 1.52 / 0.91 | 0.61 [0.33, 0.84] | -0.03 | -0.00 | 1.25 [0.95, 1.58] | 62.7 |
| Motorica | beat_wrong_0.2 | 0.88 / 1.54 | -0.66 [-0.91, -0.39] | -0.13 | -0.16 | 1.24 [0.96, 1.58] | 62.3 |
| Motorica | beat_own_0.3 | 1.95 / 1.00 | 0.96 [0.59, 1.24] | 0.06 | 0.08 | 1.58 [1.19, 2.00] | 63.0 |
| Motorica | beat_wrong_0.3 | 0.93 / 1.95 | -1.02 [-1.31, -0.70] | -0.22 | -0.21 | 1.58 [1.22, 1.98] | 63.6 |
| Motorica | real_phase_shift_wrong | 0.96 / 1.50 | -0.54 [-0.73, -0.35] | -0.31 | -0.27 | 0.98 [0.97, 1.00] | 75.9 |
| Motorica | retime_own | 0.71 / 0.72 | -0.01 [-0.20, 0.18] | -0.03 | 0.12 | 0.85 [0.65, 1.08] | 60.5 |
| Motorica | retime_wrong | 0.76 / 0.76 | 0.00 [-0.22, 0.24] | -0.11 | -0.20 | 0.83 [0.66, 1.06] | 61.8 |

**Secondary synchronization and motion quality at 0.2**。BAS 的 Gaussian width 為 3 frames。Tempo power 為 bounce 頻譜在 audio tempo ±15% 的能量占比。完整 dose、beat density、family 分層和 CIs 見 `summary.csv`，原始估計的 BPM 在 `beats.csv`。

| Subset | Condition | BAS own/wrong | Tempo power own/wrong | Self-sim. own/wrong | Bounce size × | Skate cm/s |
| --- | --- | --- | --- | --- | --- | --- |
| AIST++ | real | 0.74 / 0.59 | 0.24 / 0.22 | 0.16 / -0.02 | 1.00 | 9.33 |
| AIST++ | ordinary | 0.63 / 0.63 | 0.23 / 0.22 | 0.05 / 0.03 | 1.23 | 34.68 |
| AIST++ | beat_own_0.2 | 0.66 / 0.68 | 0.26 / 0.24 | 0.06 / 0.03 | 1.50 | 43.25 |
| AIST++ | beat_wrong_0.2 | 0.68 / 0.66 | 0.25 / 0.25 | 0.05 / 0.04 | 1.61 | 44.34 |
| FineDance all | real | 0.51 / 0.54 | 0.17 / 0.16 | 0.09 / 0.05 | 1.00 | 3.77 |
| FineDance all | ordinary | 0.60 / 0.62 | 0.23 / 0.22 | 0.09 / 0.10 | 0.77 | 21.51 |
| FineDance all | beat_own_0.2 | 0.65 / 0.66 | 0.29 / 0.25 | 0.09 / 0.09 | 0.92 | 26.96 |
| FineDance all | beat_wrong_0.2 | 0.65 / 0.65 | 0.26 / 0.29 | 0.08 / 0.09 | 1.00 | 26.01 |
| FineDance street | real | 0.59 / 0.64 | 0.23 / 0.19 | 0.08 / 0.06 | 1.00 | 4.40 |
| FineDance street | ordinary | 0.60 / 0.62 | 0.21 / 0.22 | 0.09 / 0.11 | 0.59 | 21.06 |
| FineDance street | beat_own_0.2 | 0.64 / 0.66 | 0.26 / 0.25 | 0.09 / 0.10 | 0.71 | 26.57 |
| FineDance street | beat_wrong_0.2 | 0.65 / 0.66 | 0.24 / 0.29 | 0.08 / 0.11 | 0.71 | 25.34 |
| Motorica | real | 0.62 / 0.66 | 0.19 / 0.17 | 0.04 / 0.02 | 1.00 | 6.18 |
| Motorica | ordinary | 0.66 / 0.64 | 0.22 / 0.21 | 0.04 / 0.03 | 1.14 | 27.06 |
| Motorica | beat_own_0.2 | 0.71 / 0.68 | 0.31 / 0.26 | 0.04 / 0.04 | 1.63 | 33.11 |
| Motorica | beat_wrong_0.2 | 0.67 / 0.69 | 0.25 / 0.29 | 0.04 / 0.04 | 1.57 | 34.26 |

**Interpretation.** 在 0.2 時，調換注入的 track 會反轉 FineDance street 和 Motorica 的 bounce Δ。AIST++ own 0.2 CI 跨零，own 0.3 為 **0.30 [0.17, 0.43]**，同時 acceleration 上升到 **2.85× real**。Motorica 的 own 0.2 → 0.3 將 bounce Δ 從 **0.61** 增到 **0.96**，acceleration 從 **1.25×** 增到 **1.58×**。Foot 和 whole-body Δ 反應較弱且部分反向。Real phase-shift control 能把 AIST++ 的 bounce Δ 改成 **−0.78**，acceleration 仍約 **1.00×**，顯示此 lock score 對相位敏感。兩個 retiming baselines 沒有穩定的 track specificity。六段影片已產生，但本次 audit 發現 1.8 s / 2.0 s 時基不一致；在修正前僅供姿態定性檢視，不能據此確認音畫同步。尚無 blind human ratings。

## 7. Ablation Study

| Type | Controlled comparison | Numerical result | Demonstrates |
| --- | --- | --- | --- |
| Inference | Correct vs null actions | Motorica MPJPE 32.58 → 20.30 cm; paired -12.27 [-15.84, -9.05] | Reference codes 改善同骨架重建 |
| Inference | Correct / wrong / null actions | AIST++ → FineDance mean ρ 0.419 / 0.280 / 0.044 | Condition specificity；wrong donor 仍有殘餘相關 |
| Inference | Bridge sampler vs pin sampler | AIST++ seam 1.76 [1.07, 2.80] vs 351.65 [126.61, 679.68]; landing 均 0 cm | Checkpoint–sampling path 相容性 |
| Baseline | Bridge vs SLERP | LaFAN1 gap 45 L2P 2.297 vs 3.447; NPSS 0.3838 vs 0.4493 | 長 gap 的 motion fidelity |
| Inference | Text-only vs no text | Travel 46.0 [37.9, 53.7] pp; bits/action -0.801 [-0.928, -0.670] | 文字改善 action prediction 與控制 |
| Inference | Oracle vs Phi | Reach 3.2 [-2.3, 9.1] pp | 此樣本未顯示可靠額外提升；不是 equivalence proof |
| Inference | Both guidance vs guidance 1 | Level 16.2 [5.1, 28.3] pp at seed 0 | Guidance 有 dial-specific 效果 |
| Inference | Correct vs swapped track, mix 0.2 | FineDance street bounce Δ 0.41 [0.23, 0.59] vs -0.44 [-0.65, -0.26] | Bounce 回應指定 track 的相位 |
| Inference | Audio dose 0.1 / 0.2 / 0.3 | Motorica own Δ 0.23 / 0.61 / 0.96; acceleration 1.03 / 1.25 / 1.58× | Synchronization 與 roughness 共同增加 |
| Inference | 2 / 5 / 10 Euler NFE | FineDance subset MPJPE 18.37 / 19.63 / 20.49 cm | 更多 steps 不保證較低 joint error |
| Architecture/training | Smaller prior, hand-made codes, no-bridge training, direct dials, relative positions | — | 未完成 matched trained-checkpoint ablations |

## 8. Scientific Findings

本次 test matrices 支持的是條件敏感性、特定 kinematic attributes 和 short-window interpolation，不足以宣稱完整 action semantics、自然語言理解、SOTA 或 naturalness。所有對照都使用同一封存 generator；沒有新的 matched architecture-level retraining。

- **最強的證據**是參考 latent actions 的組合對照、跨 skeleton 的 travel transfer，以及 bridge 的精確落點與 LaFAN1 長 gap 表現。五個資料集的 correct-vs-null paired error CIs 都低於零。Naive retarget 的 ρ 為 **0.922–0.997**，說明低位元率 codes 和完整 rotations 之間仍有資訊落差。
- **Prompt claim** 可寫成文字改善 action prediction 和特定運動屬性，travel 效應最大，reach 的增益不確定。Travel sweep ρ 為 **0.83–0.92**。目前未建立可靠的 genre/style accuracy，也無本次 test 證據證明 Phi 勝過 small transformer。
- **Music claim** 可寫成在固定 reference actions 下，phase-based noise 使部分資料集的 **pelvis bounce** 對注入 track 呈方向一致的 timing response，並伴隨 roughness。全面的 foot/whole-body synchronization、音樂選擇動作、自然度提升都缺乏足夠證據。Real-shift control 顯示 metric 可對相位調整強烈反應。
- **Unexpected / disappointing** — Wrong transfer 在部分 pairs 有明顯正相關；Oracle reach 僅約 41%；planner 有語義漂移；100STYLE 的 raw acceleration ratio 高；time-shift error 全部有明顯殘差；LaFAN1 5-frame NPSS bridge **.0024**、SLERP **.0023**。Pin/condition 的巨大值最適合用來描述 checkpoint–sampler mismatch。
- **Historical only** — README 的 400k-step 模型在 AIST++ 有/無 actions 為 **20.9/33.2 cm**。歷史 keyframe 表在 AIST++ 的 bridge/pin/condition seam 為 **5.3/13.2/10.0×**。小 Transformer vs Phi 的 historical text-only bits 為 **3.98 vs 3.74**。先前 phase noise 0.2 的 pooled bounce 為 **1.07/0.79**、acceleration **2.1×**；舊 audio adapter、audio gradient optimization、見過 Motorica 的模型與 direct dial conditioning 也僅為歷史佐證。上述結果涉及不同 checkpoints、samples 或聚合規則，應獨立標為 Historical。

## 9. Remaining Work and Audit Risks

| Priority | Work and reason |
| --- | --- |
| Essential before submission | 將 checkpoints、dirty evaluation source、fixtures、row schema、logs、圖與 summaries 一併保存或提交。正式稿應寫清 test-only rerun、Motorica 排除範圍、sampling-only pin 對照、不同樣本分母、會跨 0 的 CIs 和多重比較屬探索性。 |
| Essential if making a clean zero-shot claim | 追查 packed normalization、dial/bridge calibration 和 cache 的訓練來源。目前只有 checkpoint args 和本次 retrieval path 可核對。 |
| Essential if claiming a clean wrong-action control | Wrong donor 採同 dataset 下一序列的第一個 window，非多次獨立 permutation。排序或 style 相關可提升 wrong ρ。可先用現有 rows 檢查 donor label overlap，再決定是否要重抽。 |
| Essential if making whole-body/music quality claims | 對固定 clips 進行盲聽看評分，並驗證音訊 offset、beat phase 分類和 donor tempo matching。現有 lock 可被 shift 改變。 |
| Optional | 補獨立 label classifier、更多 free-form planner annotations、更多 transfer seeds、matched tempo controls、operator-level pin/bridge controls。Small prior 或 Stage 1 checkpoint 若取得，即可做推論對照。all-feature audio noise、完整 DNO、音訊梯度 optimization 皆可列後續。 |
| Requires new training only for expanded claims | Hand-made/不同容量 FSQ、matched diffusion、direct dial、relative positions、generator audio adapter。若採上述保守 claim，新增訓練不是必要條件；若嚴格 zero-shot calibration audit 失敗，必須縮小 claim，不能直接假定不需重做實驗。 |

其他 reviewer 應注意的計算面限制：

- **Essential retrieval correction**：若要報 text-only retrieval，必須從文字已給的 bins / phrases 選 donor，不能使用連續 GT query；這需要新的 inference comparison，本次未執行。
- **Essential preview timing correction**：Pillow metadata 實查三份 GIF 都是 30 frames × 60 ms = **1.8 s**；六份 MP4 也都是 **1.8 s**，卻對應 60 frames / 30 fps = **2.0 s** 的來源 motion。15 fps GIF 的 delay quantization 壓縮了播放時間，音畫可能逐步偏移；重編成正確固定時基後才可做同步主張或 blind ratings。原 CSV 指標是在原始 30 fps arrays 上計算，未因 GIF 播放速度而改變。
- **Motorica calibration provenance**：封存 index 有 102 train sequences 且缺少當前 builder 的 `holdout` 欄；可見 `statistics()`、`bridge_curve()`、`dials()` 都依 packed `split=train` 選資料。若封存資料由相同路徑產生，這些校準可包含 Motorica。不能把 checkpoint 的 `exclude=[motorica]` 自動擴張為所有 preprocessing 都完全未見 Motorica。
- **Jitter scope**：本次版本量的是 second-difference acceleration / seam 和 absolute acceleration，沒有重新量測 Historical 的 >4-Hz power、jerk 或 spectral jitter ratios。
- **Architecture ablation**：bridge/pin/condition 是同一 bridge-trained checkpoint 的 sampling-path 改動，巨大的 pin seam 不能當作匹配訓練後的 bridge architecture causal effect。

- Acceleration ratios 對接近靜止的 ground-truth windows 很敏感。極大的 100STYLE 和 partially pooled FineDance ratios 應搭配 absolute `accel_cm_per_frame2`、per-sequence distributions、robust summaries 及影片。Contact skate 以 reference contacts 計算。AIST++ 足部資料較弱。
- AIST++ 採 own-track bootstrap，wrong donor 有跨序列重用，尚未對 own/wrong 兩端做聯合 resampling。Transfer bootstrap 也僅以 source 序列聚類。FineDance Classic 只有 3 條，無法支撐全 genre claim。
- Prompt pooled 139 sequences 中 73 條是 100STYLE。Dial hit 採訓練 quantiles/per-dataset level calibration，Motorica 使用 pooled calibration。Bits 的 audio branch 在 batch 內以 activation std 做 rescaling。完整 clips 中 `previous` 使用 preceding reference codes，這些 teacher-forced bits 與 autoregressive motion hit rates 分開解讀。
- Summary 的 `reference` 欄代表 paired contrast。大部分條件以 `sequence_id/start/seed/expected` 對齊。Deterministic baselines 使用同 window 的參考 seed 均值。各類 95% CI 為 nominal，未做 multiplicity adjustment。Single-window guide/DNO 和 two-case planner 都屬探索性。
- Counterfactual phrase sweeps 沒有把其他 dials 固定在指定數值，也沒有完整的 off-diagonal causal leakage study，不能主張五個 prompt dials 已獨立 disentangled。
- Planner vocabulary 由完整 packed index 建立，包含 held-out label/style 名稱，並非嚴格只取 prior-training vocabulary；兩個 planner cases 不能支持 open-vocabulary generalization。
- 多數 motion / transfer / prompt 正式輸出只保存 scalar metrics、dials 與部分 codes，未保存全部 generated joint trajectories；完整逐幀重查需要重新推論。只有 beat previews 有 12 份 joint NPZ。
- Prior、oracle 和 retrieval 用封存 cache，motion/audio 的 reference codes 由目前 generator 重編碼。Prior tag 和 packed rows 相符，尚未逐 row 執行 cache regeneration checksum。評估以短 windows 為主，長段 motion coherence 尚未量測。

## 10. Deliverables and Reproduction

下列 `R=results/evaluation-67022732` 連到 `/home/hnyu/rhythmflow-542final/eval/67022732`。所有 CSV counts 不含 header。新增 audit 檔案列於本節末；dataset CSV 的 current summary 為唯一數值版本。

| Path | Contents |
| --- | --- |
| `R/summary.csv` | 6,580 final estimates / CI rows，含 retrieval refresh |
| `R/stages.tsv`、`R/{prompt-smoke,prompt,motion,beats,summary}.log` | Stage exits/time，GPU smoke 77s、prompt 162s、motion 551s、beats 118s、第一次 summary 111s |
| `R/motion/{motion,keyframes,transfer,lafan,sampling_diagnostics}.csv` | 4,170 / 2,790 / 1,930 / 26,784 / 400 rows |
| `R/prompt/{prompt,prior_bits,dial_sweep,planner}.csv` | 2,224 / 834 / 600 / 24 rows |
| `R/beats/beats.csv` | 1,250 rows，逐序列 own/wrong track 和 quality |
| `R/{motion,prompt,beats,prompt-smoke}/metadata.json` | Parameters、checkpoint hashes、split、seeds；retrieval refresh 由獨立 log 記錄 |
| `R/prompt-smoke/{prompt,prior_bits}.csv` | 40 / 30 validation smoke rows |
| `R/beats/preview_{aistpp,finedance,motorica}_{real,ordinary,beat_own_0.2,beat_wrong_0.2}.npz` | 12 pre-render joint clips |
| `R/beats/previews/` | Three dataset GIFs and six `{dataset}_{own,wrong}.mp4`，已確認音訊/video tracks |
| `docs/{method.png,method_assets.npz,method_diagram.py}`、`docs/{inbetween,transfer,prompt_travel,prompt_zombie}.gif` | 隊友先前 method figure / demos，屬 Historical，不是本次 test 的新動畫 |
| `results/beat-tradeoff-67022732.png` | Bounce locking / acceleration trade-off 及 bootstrap intervals |
| `$HOME/rhythmflow-542final/smoke/{motion,beat}/`、`smoke/summary.csv` | CPU smoke 的 val artifacts |
| `$HOME/rhythmflow-542final/logs/` | 四份 Slurm stdout logs |

**Last recorded SLURM accounting**，Great Lakes 當地時間 2026-11-30，account `eecs542f26s001_class`。下表取自先前保存的 accounting 報告，logs / outputs 支持 payload 已完成；本次即時重查失敗，故不是 live queue snapshot。只列已識別的四個本次評估 jobs，歷史訓練 job IDs 未隨 checkpoint 封存。

| Job ID | Name | Partition | Last recorded State / Exit | Start → End | Elapsed | GPUs | Log filename |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 67022703 | rf-cpu-smoke | standard | COMPLETED / 0:0 | 11:16:23 → 11:18:37 | 00:02:14 | 0 | `rf-cpu-smoke-67022703.out` |
| 67022732 | rf-evaluation | gpu | COMPLETED / 0:0 | 11:24:35 → 11:41:39 | 00:17:04 | 1 | `rf-evaluation-67022732.out` |
| 67022769 | rf-preview | standard | COMPLETED / 0:0 | 11:41:47 → 11:43:37 | 00:01:50 | 0 | `rf-preview-67022769.out` |
| 67022969 | rf-retrieval | gpu | COMPLETED / 0:0 | 11:43:36 → 11:46:16 | 00:02:40 | 1 | `rf-retrieval-67022969.out` |

**Reproduction commands**。從 repo root 執行，以下只作重現紀錄；本次均未執行，會啟動 inference 的命令需另行提交。現有環境位於 `$HOME/.venvs/rhythmflow-542final`，資料來自指定 shared `data.tar`，`weights.tar` 已解出。

```bash
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/shared_data/rueyday_542final
A=eecs542f26s001_class
RF="$HOME/rhythmflow-542final"
PY="$HOME/.venvs/rhythmflow-542final/bin/python"
D="$RF/data/processed/unified"
R="$RF/eval/67022732"

# When staging into a fresh, writable location
tar -xf "$S/weights.tar"
tar -xf "$S/data.tar" -C "$RF" data/processed/unified/packed \
  data/processed/audio_30fps data/processed/unified/audio/finedance \
  data/processed/unified/audio/motorica
tar -xf "$S/data.tar" -C "$RF" --wildcards 'data/raw/lafan1/*.bvh'

# Submit the complete suite into a new job-numbered output directory
sbatch --account="$A" --partition=gpu --gpus=1 --cpus-per-task=5 \
  --mem=40G --time=01:00:00 --job-name=rf-evaluation \
  --output="$RF/logs/%x-%j.out" experiments/eval_job.sh "$RF" "$PY"

# Postprocess a completed run on CPU, substituting the intended run path
"$PY" -I experiments/eval_summary.py "$R" --draws 1000
module load ffmpeg/7.1.0
"$PY" -I experiments/eval_preview.py "$R/beats" --archive "$S/data.tar"

# Historical refresh command, for a prompt.csv with old retrieval donors
"$PY" -I experiments/eval_prompt.py --device cuda --data "$D" \
  --out "$R/prompt" --refresh-retrieval
```

現版 full prompt run 已包含 exact-caption priority。若重新生成 bootstrap tables，數值仍應以同一份逐筆 results 與 protocol 為準。若需要引用原始資料，請使用及遵守各 dataset 的原始 license。

### Audit additions and reproducibility

- `results/final_report_checkpoint_audit_20261130.json`：本次 CPU 讀取兩份 checkpoint 的完整 args、keys、SHA-256 與 runtime metadata。
- `results/final_report_audit_20261130.json`：current summary SHA-256、各 CSV counts、report-only bootstrap 數值及查核時間。
- `results/FINAL_EVALUATION_SUMMARY.before_audit_20261130.md`：本次核對前的報告快照；不應作為最終數值版本。
- 本報告主要 tables 的 dataset-level CI 直接來自保存的 `summary.csv`；Pooled hit / bits、seed-0 guidance 和文字中 paired prompt gains 為本次 **Audit re-aggregation**，reset seed 2026、1,000 sequence-bootstrap draws。它們沒有新增 motion samples。
- `results/beat-tradeoff-67022732.png` 的 y-axis 為 **given − other**；主表 Δ 為固定 **own − wrong**，因此 swapped-track 曲線的符號會反轉。圖早於 final retrieval refresh summary，正式稿應統一引用同一份 summary 的 CIs。
- 本次重新確認三份 GIF 的 duration 為 1.8 s，六份 MP4 均含 H.264 + AAC 且 duration 1.8 s；尚未重新編碼。

```bash
# Report audit only: no GPU, no model sampling, no SLURM submission
cd /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final
/home/hnyu/.venvs/rhythmflow-542final/bin/python -I experiments/report_audit.py
```
