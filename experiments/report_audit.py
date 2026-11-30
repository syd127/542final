"""Audit saved evaluation rows and refresh the report. No model inference or jobs.

Saved summary.csv supplies dataset-level CIs. Pooled/paired report-only statistics
are recomputed from existing rows with sequence bootstrap, 1000 draws, seed 2026.
The original summary.csv and experiment outputs are never modified.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/evaluation-67022732'
DS = ['aistpp', 'finedance', 'motorica', 'lafan1', '100style']
LABEL = dict(zip(DS, ['AIST++', 'FineDance', 'Motorica', 'LaFAN1', '100STYLE']))
DIALS = ['energy', 'travel', 'level', 'reach', 'updown']


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |',
                      '| ' + ' | '.join(['---']*len(header)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def format_value(row, digits=2, scale=1., ci=True):
    def value(k):
        try: return float(row[k])*scale
        except (KeyError, TypeError, ValueError): return np.nan
    v, lo, hi = (value(k) for k in ['estimate', 'ci_low', 'ci_high'])
    if not np.isfinite(v): return '—'
    result = f'{v:.{digits}f}'
    if ci and np.isfinite(lo) and np.isfinite(hi):
        result += f' [{lo:.{digits}f}, {hi:.{digits}f}]'
    return result


def main():
    report = ROOT/'FINAL_EVALUATION_SUMMARY.md'
    backup = ROOT/'results/FINAL_EVALUATION_SUMMARY.before_audit_20261130.md'
    if not backup.exists(): backup.write_text(report.read_text())
    text = backup.read_text()
    saved = read(RUN/'summary.csv')
    lookup = {(r['table'],r['subset'],r['condition'],r['metric'],r['unit'],r['reference']):r for r in saved}
    raw = {p.stem:read(p) for folder in ['motion','prompt','beats'] for p in (RUN/folder).glob('*.csv')}
    audit = dict(checked_at=datetime.now().astimezone().isoformat(),new_inference=False,
        new_training=False,new_slurm_submissions=False,summary_rows=len(saved),
        summary_sha256=hashlib.sha256((RUN/'summary.csv').read_bytes()).hexdigest(),
        row_counts={k:len(v) for k,v in raw.items()},
        condition_counts={k:dict(Counter(r['condition'] for r in v)) for k,v in raw.items()},
        aggregation=dict(draws=1000,seed=2026,unit='sequence',
                         saved_dataset_CIs='Copied verbatim from current summary.csv',
                         report_only_pooled_CIs='Existing CSV rows only; generator reset to seed 2026 per statistic'),
        report_only_statistics={})

    def get(t,ds,c,m,unit='sequence',reference=''):
        return lookup[(t,ds,c,m,unit,reference)]

    def f(t,ds,c,m,d=2,s=1.,ci=True,unit='sequence',reference=''):
        return format_value(get(t,ds,c,m,unit,reference),d,s,ci)

    def replace(header, rows):
        nonlocal text
        first='| '+' | '.join(header)+' |'
        pattern=re.escape(first)+r'\n(?:\|[^\n]*\|\n?)+'
        text,n=re.subn(pattern,lambda _:table(header,rows)+'\n',text,count=1)
        if n!=1:raise ValueError('Table not found: '+first)

    def cluster_values(rows,condition,metric,seed=None,music_only=False):
        groups=defaultdict(list)
        for r in rows:
            if r['condition']!=condition:continue
            if seed is not None and int(r['seed'])!=seed:continue
            if music_only and r.get('has_music')!='1':continue
            try:v=float(r.get(metric,''))
            except ValueError:continue
            if np.isfinite(v):groups[r['sequence_id']].append(v)
        return {k:float(np.mean(v)) for k,v in groups.items()}

    def pooled(t,c,m,reference=None,seed=None,music_only=False):
        values=cluster_values(raw[t],c,m,seed,music_only)
        if reference is not None:
            ref=cluster_values(raw[t],reference,m,seed,music_only)
            values={k:v-ref[k] for k,v in values.items() if k in ref}
        v=np.array([values[k] for k in sorted(values,key=int)])
        rng=np.random.default_rng(2026)
        lo,hi=np.percentile(v[rng.integers(0,len(v),(1000,len(v)))].mean(1),[2.5,97.5])
        result=dict(estimate=float(v.mean()),ci_low=float(lo),ci_high=float(hi),n_units=len(v))
        audit['report_only_statistics'][f'{t}/{c}/{m}/ref={reference}/seed={seed}/music={music_only}']=result
        return result

    replace(['Dataset','Correct','Wrong','None','Correct − None'],[
        [LABEL[ds]]+[f('motion',ds,c,'joint_cm') for c in ['correct','wrong','none']]
        +[f('motion',ds,'correct','joint_cm',reference='none')] for ds in DS])

    codes={ds:len({int(code) for r in raw['motion'] if r['dataset']==ds and r['condition']=='correct'
                   for code in r['reference_codes'].split()}) for ds in DS}
    replace(['Dataset','Code recovery % C/W/N','Acceleration × C/W/N','Contact skate cm/s C/W/N',
             'Seed diversity cm C/W/N','Correct code coverage / 64'],[
        [LABEL[ds]]+[' / '.join(f('motion',ds,c+('_diversity' if metric=='diversity_cm' else ''),metric,
             digits,scale,False) for c in ['correct','wrong','none'])
             for metric,digits,scale in [('code_recovery',1,100),('accel_ratio',2,1),
                 ('reference_contact_skate_cm_s',2,1),('diversity_cm',2,1)]]+[codes[ds]] for ds in DS])

    pairs=list(dict.fromkeys((r['dataset'],r['transfer_target']) for r in raw['transfer']))
    replace(['Source → Target','Windows','Correct','Wrong','None','Same body','Naive retarget'],[
        [f'{LABEL[a]} → {LABEL[b]}',sum(r['dataset']==a and r['transfer_target']==b and r['condition']=='correct' for r in raw['transfer'])]
        +[f"{np.mean([float(get('transfer',a+'/'+b,c,'rho_'+d)['estimate']) for d in DIALS]):.3f}"
          for c in ['correct','wrong','none','same_body','naive_retarget']] for a,b in pairs])
    replace(['Source → Target','Energy ρ','Travel ρ','Level ρ','Reach ρ','Upper/lower ρ'],[
        [f'{LABEL[a]} → {LABEL[b]}']+[f('transfer',a+'/'+b,'correct','rho_'+d) for d in DIALS] for a,b in pairs])

    replace(['Dataset','Method','Landing cm','Seam ×','Whole-clip accel. ×','Joint error cm'],[
        [LABEL[ds],c]+[f('keyframes',ds,c,m,ci=m=='seam_ratio')
         for m in ['key_cm','seam_ratio','accel_ratio','joint_cm']]
        for ds in DS for c in ['bridge','slerp','pin','condition','guide','dno']])
    replace(['Dataset','NFE 2','NFE 5','NFE 10','Shift 15','Shift 30'],[
        [LABEL[ds]]+[f('sampling_diagnostics',ds,'steps_'+str(n),'joint_cm',ci=False) for n in [2,5,10]]
        +[f('sampling_diagnostics',ds,'shift_'+str(n),'equivariance_error',3) for n in [15,30]] for ds in DS])
    replace(['Gap (frames)','Method','L2P','L2Q','NPSS'],[
        [gap,c]+[f('lafan',f'lafan1/{gap}.0',c,m,3 if m!='npss' else 4,
                 unit='window_weighted' if m!='npss' else 'sequence') for m in ['l2p','l2q','npss']]
        for gap in [5,15,30,45] for c in ['zero_velocity','slerp','bridge']])

    prompt_header=['Condition','Energy','Travel','Level','Reach','Upper/lower']
    replace(prompt_header,[[c]+[format_value(pooled('prompt',c,'hit_'+d),1,100) for d in DIALS]
                          for c in ['real','phi_no_text','phi_text','oracle','retrieval']])
    replace(['Dataset']+prompt_header,[[LABEL[ds],c]+[f('prompt',ds,c,'hit_'+d,1,100,False) for d in DIALS]
             for ds in DS for c in ['phi_no_text','phi_text','oracle','retrieval']])
    modes=['no_text','music_only','previous_only','text_only','text_previous','all']
    replace(['Subset']+modes,[[LABEL[ds]]+[f('prior_bits',ds,c,'bits_per_action',3,ci=False) for c in modes] for ds in DS]
        +[[label]+[format_value(pooled('prior_bits',c,'bits_per_action',music_only=music),3) for c in modes]
          for label,music in [('Pooled',False),('Audio available',True)]])
    replace(['Condition at seed 0','Energy','Travel','Level','Reach','Upper/lower'],[
        [c]+[format_value(pooled('prompt',c,'hit_'+d,seed=0),1,100) for d in DIALS]
        for c in ['phi_text','text_guidance_3','action_guidance_2.5','both_guidance']])
    replace(['Dataset','Energy ρ','Travel ρ','Level ρ','Reach ρ','Upper/lower ρ'],[
        [LABEL[ds]]+[f('dial_sweep',ds,'dial_sweep','rho_'+d) for d in DIALS] for ds in DS])
    replace(['Dataset','Energy hit %','Travel hit %','Level hit %','Reach hit %','Upper/lower hit %'],[
        [LABEL[ds]]+[f('dial_sweep',ds,'dial_sweep','hit_'+d,1,100) for d in DIALS] for ds in DS])

    beat_groups=[('AIST++','aistpp','track'),('FineDance all','finedance_all','sequence'),
                 ('FineDance street','finedance/Street','sequence'),('Motorica','motorica','sequence')]
    conditions=['real','ordinary','beat_own_0.1','beat_wrong_0.1','beat_own_0.2','beat_wrong_0.2',
                'beat_own_0.3','beat_wrong_0.3','real_phase_shift_wrong','retime_own','retime_wrong']
    replace(['Subset','Condition','Bounce own / wrong','Bounce Δ','Foot Δ','Body Δ','Accel. ×','Recovery %'],[
        [label,c,' / '.join(f('beats',subset,c,'bounce_lock_'+side,ci=False,unit=unit) for side in ['own','wrong'])]
        +[f('beats',subset,c,signal+'_own_minus_wrong',unit=unit,ci=signal=='bounce') for signal in ['bounce','foot','body']]
        +[f('beats',subset,c,'accel_ratio',unit=unit),f('beats',subset,c,'code_recovery',1,100,False,unit=unit)]
        for label,subset,unit in beat_groups for c in conditions])
    replace(['Subset','Condition','BAS own/wrong','Tempo power own/wrong','Self-sim. own/wrong','Bounce size ×','Skate cm/s'],[
        [label,c]+[' / '.join(f('beats',subset,c,key+'_'+side,ci=False,unit=unit) for side in ['own','wrong'])
            for key in ['bas','tempo_power','symmetry']]
        +[f('beats',subset,c,'bounce_size_ratio',ci=False,unit=unit),
          f('beats',subset,c,'reference_contact_skate_cm_s',ci=False,unit=unit)]
        for label,subset,unit in beat_groups for c in ['real','ordinary','beat_own_0.2','beat_wrong_0.2']])

    # Compare saved baselines with Ubisoft evaluate_test.py; no new inference.
    official={
        ('zero_velocity','l2p'):[(1.52295,1.52305),(3.69435,3.69445),(6.60015,6.60025),(9.32885,9.32895)],
        ('slerp','l2p'):[(.37285,.37295),(1.24875,1.24885),(2.31575,2.31585),(3.44685,3.44695)],
        ('zero_velocity','l2q'):[(.550,.565),(1.095,1.105),(1.505,1.515),(1.805,1.815)],
        ('slerp','l2q'):[(.215,.225),(.615,.625),(.975,.985),(1.245,1.255)],
        ('zero_velocity','npss'):[(.00525,.00535),(.05215,.05225),(.23175,.23185),(.49175,.49185)],
        ('slerp','npss'):[(.00225,.00235),(.03905,.03915),(.20125,.20135),(.44925,.44935)]}
    checks=[]
    for (condition,metric),ranges in official.items():
        for gap,(lo,hi) in zip([5,15,30,45],ranges):
            val=float(get('lafan',f'lafan1/{gap}.0',condition,metric,
                          unit='window_weighted' if metric!='npss' else 'sequence')['estimate'])
            checks.append(dict(condition=condition,metric=metric,gap=gap,estimate=val,
                               expected_low=lo,expected_high_exclusive=hi,passed=lo<=val<hi))
    audit['lafan_official_range_checks']=checks

    # Replace narrative contrasts with the same saved/explicitly audited estimators.
    a=format_value(pooled('prior_bits','text_only','bits_per_action',reference='no_text'),3)
    b=format_value(pooled('prior_bits','all','bits_per_action',reference='text_previous',music_only=True),3)
    text=re.sub(r'`text_only − no_text` 為 \*\*.*?\*\* bits/action。50 條有音樂序列中，`all − text_previous` 為 \*\*.*?\*\*。',
        '`text_only − no_text` 為 **'+a+'** bits/action。50 條有音樂序列中，`all − text_previous` 為 **'+b+'**。',text)
    music_alone=format_value(pooled('prior_bits','music_only','bits_per_action',reference='no_text',music_only=True),3)
    text=text.replace('### Guidance, dial sweep and planner',
        '**Audit re-aggregation:** 在 audio-available subset，`music_only − no_text` = **'+music_alone+
        '** bits/action。因此不能將「已有 text + previous 時的邊際增益不顯著」寫成「audio 完全無資訊」。\n\n### Guidance, dial sweep and planner')
    gain=[format_value(pooled('prompt','both_guidance','hit_'+d,reference='phi_text',seed=0),1,100) for d in ['level','travel','reach']]
    text=re.sub(r'Both guidance 對 level 的配對改善 .*?這是探索性對照。',
        f'Both guidance 對 level 的配對改善 **{gain[0]} pp**，travel **{gain[1]} pp**，reach **{gain[2]} pp**。這是探索性對照。',text)
    hit_gain=[format_value(pooled('prompt','phi_text','hit_'+d,reference='phi_no_text'),1,100) for d in DIALS]
    oracle_gain=[format_value(pooled('prompt','oracle','hit_'+d,reference='phi_text'),1,100) for d in ['reach','travel','level']]
    bottleneck=('**Bottleneck.** Phi − no text 的 paired hit gains：'+', '.join(f'{d} **{v} pp**' for d,v in zip(DIALS,hit_gain))+'. '
        +'Oracle − Phi：'+', '.join(f'{d} **{v} pp**' for d,v in zip(['reach','travel','level'],oracle_gain))+'. '
        +'Oracle decoder replay 仍有明顯誤差，與 latent representation / generator 聯合路徑瓶頸一致；不能拆分 FSQ、encoder 與 generator 的責任。CI 跨 0 不等於已證明兩者等效，也不能證明 prior 已沒有改進空間。Oracle 是 replay diagnostic，不是嚴格的 performance upper bound。')
    text=re.sub(r'\*\*Bottleneck\.\*\*.*?(?=\n\n## 6\.)',lambda _:bottleneck,text,flags=re.S)
    replace(['Type','Controlled comparison','Numerical result','Demonstrates'],[
        ['Inference','Correct vs null actions',
         'Motorica MPJPE '+f('motion','motorica','none','joint_cm',ci=False)+' → '+f('motion','motorica','correct','joint_cm',ci=False)
         +' cm; paired '+f('motion','motorica','correct','joint_cm',reference='none'),
         'Reference codes 改善同骨架重建'],
        ['Inference','Correct / wrong / null actions','AIST++ → FineDance mean ρ 0.419 / 0.280 / 0.044',
         'Condition specificity；wrong donor 仍有殘餘相關'],
        ['Inference','Bridge sampler vs pin sampler','AIST++ seam '+f('keyframes','aistpp','bridge','seam_ratio')
         +' vs '+f('keyframes','aistpp','pin','seam_ratio')+'; landing 均 0 cm','Checkpoint–sampling path 相容性'],
        ['Baseline','Bridge vs SLERP','LaFAN1 gap 45 L2P 2.297 vs 3.447; NPSS 0.3838 vs 0.4493',
         '長 gap 的 motion fidelity'],
        ['Inference','Text-only vs no text','Travel '+hit_gain[1]+' pp; bits/action '+a,'文字改善 action prediction 與控制'],
        ['Inference','Oracle vs Phi','Reach '+oracle_gain[0]+' pp','此樣本未顯示可靠額外提升；不是 equivalence proof'],
        ['Inference','Both guidance vs guidance 1','Level '+gain[0]+' pp at seed 0','Guidance 有 dial-specific 效果'],
        ['Inference','Correct vs swapped track, mix 0.2','FineDance street bounce Δ '
         +f('beats','finedance/Street','beat_own_0.2','bounce_own_minus_wrong')+' vs '
         +f('beats','finedance/Street','beat_wrong_0.2','bounce_own_minus_wrong'),'Bounce 回應指定 track 的相位'],
        ['Inference','Audio dose 0.1 / 0.2 / 0.3','Motorica own Δ 0.23 / 0.61 / 0.96; acceleration 1.03 / 1.25 / 1.58×',
         'Synchronization 與 roughness 共同增加'],
        ['Inference','2 / 5 / 10 Euler NFE','FineDance subset MPJPE 18.37 / 19.63 / 20.49 cm',
         '更多 steps 不保證較低 joint error'],
        ['Architecture/training','Smaller prior, hand-made codes, no-bridge training, direct dials, relative positions','—',
         '未完成 matched trained-checkpoint ablations']])
    diffs='、'.join('**'+f('keyframes',ds,'slerp','joint_cm',reference='bridge')+'**' for ds in DS)
    text=re.sub(r'SLERP − bridge 的 paired error 差.*?，順序與表相同。',
        'SLERP − bridge 的 paired error 差依表順序為 '+diffs+' cm。',text)

    # Scope, freshness and newly identified methodological limitations.
    text=text.replace('本報告核對封存權重、packed index、逐筆結果、最終 summary 和 Great Lakes accounting。以下以 **New test** 表示這次實測，以 **Historical** 表示 README 的既有結果。這次僅重新彙整，未啟動新實驗或提交作業。',
        '本報告僅涵蓋 `542final/` 的 RhythmFlow。**New test** 指 2026-11-30 已完成並封存於 run 67022732 的模型推論；**Historical** 指 README 先前 validation / one-off 結果；**Audit re-aggregation** 僅重新讀取既有 CSV 計算 pooled/paired 統計。本次沒有啟動新 inference、訓練或 SLURM 作業。dataset-level 數值與 CIs 已對照當前 `summary.csv`；舊版報告部分 CI 有差異，以下使用當前檔案。')
    text=text.replace('四個本次評估作業皆已結束。無本次排程中或執行中的作業。',
        '四個已識別評估作業的最後保存 accounting 狀態皆為 COMPLETED，所有 stage logs 為 exit 0，且 final CSV/影片存在。本次即時 `squeue` 查詢逾時、`sacct` 無法連線 slurmdbd，因此不能重新確認帳號目前沒有其他 running/pending jobs。沒有觀察到未寫完的正式評估 stage。')
    text=text.replace('、EDGE、', '、').replace('EDGE、all-feature audio noise', 'all-feature audio noise')
    text=text.replace('新增模型訓練 **0 GPU-hours**。',
        '新增模型訓練 **0 GPU-hours**。此為四個已識別評估 jobs 的最後保存 accounting，非本次即時 accounting，也不代表 GPU kernel utilization。README 的歷史三階段訓練約 31 + 8 + 2 = **41 GPU-hours** 只屬估計，且涉及不同進度；整個專案歷史精確累計 GPU-hours 無足夠 accounting 可確認。')
    text=text.replace('log interval 10、keyframes 1', 'log interval **100**、keyframes 1')
    text=text.replace('Runtime 為 Python 3.11.5、PyTorch 2.6.0+cu124、Transformers 5.24.1。',
        '本次 audit 的實際 interpreter 為 Python **3.11.13**；`pyvenv.cfg` 宣告建立版本 3.11.5，先前 GPU log 未印出 Python minor version，不能以該宣告替代實際 runtime。PyTorch **2.6.0+cu124** 與 Transformers **5.24.1** 已核對。')
    text=text.replace('產生 synchronized GIF/MP4', '產生 GIF/MP4，時基問題見 §9')
    text=text.replace('Counterfactual sweeps 每 dataset 只有 2 個 `what` groups。ρ 是 requested ordinal level 與 measured percentile 的相關性，與 exact wording hit rate 衡量不同性質。小樣本的 bootstrap 可查 CSV，以下列點估計。',
        'Counterfactual sweeps 每 dataset 只有 2 個 `what` groups。ρ 是 requested ordinal level 與 measured percentile 的相關性，與 exact wording hit rate 不同。以下列當前 summary.csv 的估計與 CI；僅兩個 sequence clusters，CI 對單一案例非常敏感。')
    retrieval_warning=('**Audit finding — retrieval 不是純文字 baseline。** `Captions.retrieve()` 使用 `q = self.data.pct[row]`，'
        '即測試動作的連續 ground-truth dials，來排序 training donors；exact-caption 檢查也包含五個 bins，甚至包含 caption 未明說的中間區間。'
        '因此 donor pool 雖無 test motion，query 仍含超出文字的 oracle 資訊。表中數字保留原 `retrieval` 名稱，但論文應標成 '
        '**GT-dial-informed train retrieval**；公平的 text-only retrieval 仍未完成，不能據此主張 Phi 勝過或等同純文字 retrieval。\n\n')
    text=text.replace('**Bits/action**。',retrieval_warning+'**Bits/action**。',1)
    text=text.replace('### Caption adherence and bits\n',
        '### Caption adherence and bits\n\n`phi_no_text` 仍由 prior 抽 latent actions，與 §4 generator 的 `none` null-action path 不同。以下 retrieval 名稱沿用 CSV；其 GT-query 限制見下方 audit finding。\n')
    text=text.replace('## 8. Scientific Findings',
        '## 8. Scientific Findings\n\n本次 test matrices 支持的是條件敏感性、特定 kinematic attributes 和 short-window interpolation，不足以宣稱完整 action semantics、自然語言理解、SOTA 或 naturalness。所有對照都使用同一封存 generator；沒有新的 matched architecture-level retraining。')
    text=text.replace('現有核心 claim 無需再訓練。',
        '若採上述保守 claim，新增訓練不是必要條件；若嚴格 zero-shot calibration audit 失敗，必須縮小 claim，不能直接假定不需重做實驗。')
    text=text.replace('其他 reviewer 應注意的計算面限制：',
        '其他 reviewer 應注意的計算面限制：\n\n'
        '- **Essential retrieval correction**：若要報 text-only retrieval，必須從文字已給的 bins / phrases 選 donor，不能使用連續 GT query；這需要新的 inference comparison，本次未執行。\n'
        '- **Essential preview timing correction**：Pillow metadata 實查三份 GIF 都是 30 frames × 60 ms = **1.8 s**；六份 MP4 也都是 **1.8 s**，卻對應 60 frames / 30 fps = **2.0 s** 的來源 motion。15 fps GIF 的 delay quantization 壓縮了播放時間，音畫可能逐步偏移；重編成正確固定時基後才可做同步主張或 blind ratings。原 CSV 指標是在原始 30 fps arrays 上計算，未因 GIF 播放速度而改變。\n'
        '- **Motorica calibration provenance**：封存 index 有 102 train sequences 且缺少當前 builder 的 `holdout` 欄；可見 `statistics()`、`bridge_curve()`、`dials()` 都依 packed `split=train` 選資料。若封存資料由相同路徑產生，這些校準可包含 Motorica。不能把 checkpoint 的 `exclude=[motorica]` 自動擴張為所有 preprocessing 都完全未見 Motorica。\n'
        '- **Jitter scope**：本次版本量的是 second-difference acceleration / seam 和 absolute acceleration，沒有重新量測 Historical 的 >4-Hz power、jerk 或 spectral jitter ratios。\n'
        '- **Architecture ablation**：bridge/pin/condition 是同一 bridge-trained checkpoint 的 sampling-path 改動，巨大的 pin seam 不能當作匹配訓練後的 bridge architecture causal effect。')
    text=text.replace('六段影片提供定性檢視，尚無 blind human ratings。',
        '六段影片已產生，但本次 audit 發現 1.8 s / 2.0 s 時基不一致；在修正前僅供姿態定性檢視，不能據此確認音畫同步。尚無 blind human ratings。')
    text=text.replace('所有 CSV counts 不含 header。','所有 CSV counts 不含 header。新增 audit 檔案列於本節末；dataset CSV 的 current summary 為唯一數值版本。')
    text=text.replace('**SLURM accounting**，Great Lakes 當地時間 2026-11-30，account `eecs542f26s001_class`。',
        '**Last recorded SLURM accounting**，Great Lakes 當地時間 2026-11-30，account `eecs542f26s001_class`。下表取自先前保存的 accounting 報告，logs / outputs 支持 payload 已完成；本次即時重查失敗，故不是 live queue snapshot。只列已識別的四個本次評估 jobs，歷史訓練 job IDs 未隨 checkpoint 封存。')
    text=text.replace('| Job ID | Name | Partition | State / Exit |',
                      '| Job ID | Name | Partition | Last recorded State / Exit |')
    text=text.replace('SLERP 和 zero-velocity 的 L2P/L2Q/NPSS 均落在官方 evaluator 的驗證範圍。',
        '本次直接比對保存的 SLERP / zero-velocity 點估計與 Ubisoft `evaluate_test.py` 的官方 assertion ranges，**'+str(sum(c['passed'] for c in checks))+'/24** 項通過；沒有重新執行官方完整資料處理 pipeline。')
    # Keep conclusions numerically consistent with the selected current estimators.
    text=re.sub(r'AIST\+\+ own 0\.2 CI 跨零，own 0\.3 為 \*\*.*?\*\*',
        'AIST++ own 0.2 CI 跨零，own 0.3 為 **'+f('beats','aistpp','beat_own_0.3','bounce_own_minus_wrong',unit='track')+'**',text)
    text=re.sub(r'FineDance street bounce Δ \*\*.*?\*\* \| Bounce',
        'FineDance street bounce Δ **'+f('beats','finedance/Street','beat_own_0.2','bounce_own_minus_wrong')
        +' vs '+f('beats','finedance/Street','beat_wrong_0.2','bounce_own_minus_wrong')+'** | Bounce',text)
    text=re.sub(r'bits/action \*\*−0\.801 \[.*?\]\*\*', 'bits/action **'+a+'**',text)
    text=text.replace('Travel **+45.9 pp [37.9, 54.1]**',
        'Travel **'+hit_gain[1]+' pp**')
    text=re.sub(r'Reach \*\*\+3\.2 pp \[.*?\]\*\*', 'Reach **'+oracle_gain[0]+' pp**',text)
    text=re.sub(r'Level \*\*\+16\.2 pp \[.*?\]\*\* at seed 0', 'Level **'+gain[0]+' pp** at seed 0',text)
    text=text.replace('| New | `FINAL_EVALUATION_SUMMARY.md`',
        '| New | `experiments/report_audit.py` | 僅讀 saved CSV、核對 hashes、重建本報告與 report-only pooled/paired CIs；不執行模型 |\n| New | `FINAL_EVALUATION_SUMMARY.md`')
    text=text.replace('以下只作紀錄。','以下只作重現紀錄；本次均未執行，會啟動 inference 的命令需另行提交。')
    text=text.replace('## 1. Overall Progress\n',
        '## 1. Overall Progress\n\nGenerator / prior 的主要訓練與架構來自隊友先前工作；本次新增工作以 baseline implementation、test inference、分析及報告為主。README 的「Final evaluation not done」已被本次封存 test 結果更新，README 本身尚未同步修改。\n')
    text=text.replace('## 1. Overall Progress',
        '**Reviewer alerts：** retrieval query 使用超出文字的 GT dials；preview 的 2.0 s motion 被編為 1.8 s；Motorica preprocessing 的完全 held-out provenance 尚未證實。這些限制不應被「job completed」掩蓋，詳見 §5、§9。\n\n## 1. Overall Progress',1)
    text=text.replace('### Metrics and reporting\n',
        '### Metrics and reporting\n\n每段 2 s 有 4 個 FSQ codes、每個 code 64 選 1，名目容量最多 24 bits/clip = 12 bits/s，不含 skeleton、keyframes、text、audio 等條件成本；這不是已驗證的端到端壓縮率。推論使用封存 generator EMA、5 Euler steps、generator guidance=1，另測 guidance 2.5；GPU forward 使用 FP16 autocast。\n')
    text=text.replace('- 主評估使用封存 `test`。',
        '- 按目前 packed index 與 checkpoint `exclude=[motorica]`，可供 gradient training 的 eligible sequences 為 **1,889**：AIST++ 952、FineDance 179、LaFAN1 61、100STYLE 697；這是 eligible pool，不是每條已看過的訓練履歷。\n- 主評估使用封存 `test`。')
    text=text.replace('僅兩個 sequence clusters，CI 對單一案例非常敏感。',
        '僅兩個 sequence clusters，CI 對單一案例非常敏感，不能視為可靠的 population uncertainty。退化 CI 只代表這批 clusters 重抽後不變，不表示真實命中率沒有不確定性。')
    text=text.replace('- Planner vocabulary 由完整 packed index 建立，',
        '- Counterfactual phrase sweeps 沒有把其他 dials 固定在指定數值，也沒有完整的 off-diagonal causal leakage study，不能主張五個 prompt dials 已獨立 disentangled。\n'
        '- Planner vocabulary 由完整 packed index 建立，')
    text=text.replace('- Prior、oracle 和 retrieval 用封存 cache，',
        '- Counterfactual phrase sweeps 沒有把其他 dials 固定在指定數值，也沒有完整的 off-diagonal causal leakage study，不能主張五個 prompt dials 已獨立 disentangled。\n'
        '- Planner vocabulary 由完整 packed index 建立，包含 held-out label/style 名稱，並非嚴格只取 prior-training vocabulary；兩個 planner cases 不能支持 open-vocabulary generalization。\n'
        '- 多數 motion / transfer / prompt 正式輸出只保存 scalar metrics、dials 與部分 codes，未保存全部 generated joint trajectories；完整逐幀重查需要重新推論。只有 beat previews 有 12 份 joint NPZ。\n'
        '- Prior、oracle 和 retrieval 用封存 cache，')
    text=text.replace('| `results/beat-tradeoff-67022732.png`',
        '| `docs/{method.png,method_assets.npz,method_diagram.py}`、`docs/{inbetween,transfer,prompt_travel,prompt_zombie}.gif` | 隊友先前 method figure / demos，屬 Historical，不是本次 test 的新動畫 |\n| `results/beat-tradeoff-67022732.png`')
    text += ('\n### Audit additions and reproducibility\n\n'
        '- `results/final_report_checkpoint_audit_20261130.json`：本次 CPU 讀取兩份 checkpoint 的完整 args、keys、SHA-256 與 runtime metadata。\n'
        '- `results/final_report_audit_20261130.json`：current summary SHA-256、各 CSV counts、report-only bootstrap 數值及查核時間。\n'
        '- `results/FINAL_EVALUATION_SUMMARY.before_audit_20261130.md`：本次核對前的報告快照；不應作為最終數值版本。\n'
        '- 本報告主要 tables 的 dataset-level CI 直接來自保存的 `summary.csv`；Pooled hit / bits、seed-0 guidance 和文字中 paired prompt gains 為本次 **Audit re-aggregation**，reset seed 2026、1,000 sequence-bootstrap draws。它們沒有新增 motion samples。\n'
        '- `results/beat-tradeoff-67022732.png` 的 y-axis 為 **given − other**；主表 Δ 為固定 **own − wrong**，因此 swapped-track 曲線的符號會反轉。圖早於 final retrieval refresh summary，正式稿應統一引用同一份 summary 的 CIs。\n'
        '- 本次重新確認三份 GIF 的 duration 為 1.8 s，六份 MP4 均含 H.264 + AAC 且 duration 1.8 s；尚未重新編碼。\n\n'
        '```bash\n# Report audit only: no GPU, no model sampling, no SLURM submission\n'
        'cd /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final\n'
        '/home/hnyu/.venvs/rhythmflow-542final/bin/python -I experiments/report_audit.py\n'
        '```\n')
    audit['live_slurm_status']='unconfirmed: squeue timed out, sacct failed to connect to slurmdbd'
    audit['checkpoint_audit_file']='results/final_report_checkpoint_audit_20261130.json'
    audit['git_head']=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    audit['git_status']=subprocess.run(['git','status','--short'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    code=[ROOT/'README.md',ROOT/'requirements.txt',ROOT/'make_dataset/make_dataset.py']
    code += list((ROOT/'src').glob('*.py'))+list((ROOT/'src').glob('*.sbatch'))
    code += list((ROOT/'experiments').glob('*.py'))+list((ROOT/'experiments').glob('*.sh'))
    audit['code_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code)}
    packed=Path('/home/hnyu/rhythmflow-542final/data/processed/unified/packed')
    audit['packed_small_file_sha256']={str(packed/name):hashlib.sha256((packed/name).read_bytes()).hexdigest()
        for name in ['index.json','dials.npz','codes_bridge_loo.npy','skeletons.npz','bridge_curve.npy']}
    audit['output_inventory']={}
    for folder in [RUN,RUN/'motion',RUN/'prompt',RUN/'beats',RUN/'beats/previews',RUN/'prompt-smoke']:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                audit['output_inventory'][str(path.relative_to(ROOT))]=dict(bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    audit['video_timing']=dict(source_seconds=2.0,gif_frames=30,gif_frame_ms=60,gif_seconds=1.8,mp4_seconds=1.8)
    report.write_text(text)
    (ROOT/'results/final_report_audit_20261130.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    print(f'Updated {report}: {len(text.splitlines())} lines, {len(text.encode())} bytes; no new experiments')


if __name__=='__main__':main()
