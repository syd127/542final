"""Export an English snapshot of the archived report tables without inference.

Saved summary.csv supplies dataset-level CIs. Pooled/paired report-only statistics
are recomputed from existing rows with sequence bootstrap, 1000 draws, seed 2026.
The original summary.csv and experiment outputs are never modified.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.source
    tables = []
    saved = read(source / "summary.csv")
    lookup = {(r['table'],r['subset'],r['condition'],r['metric'],r['unit'],r['reference']):r for r in saved}
    raw = {p.stem:read(p) for folder in ['motion','prompt','beats'] for p in (source/folder).glob('*.csv')}
    audit = dict(checked_at=datetime.now().astimezone().isoformat(),new_inference=False,
        new_training=False,new_slurm_submissions=False,summary_rows=len(saved),
        summary_sha256=hashlib.sha256((source/'summary.csv').read_bytes()).hexdigest(),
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
        rows = [["retrieval_gt_dial" if value == "retrieval" else value for value in row] for row in rows]
        tables.append(table(header, rows))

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

    # Keep the report-only numeric contrasts alongside the archived tables.
    pooled("prior_bits", "text_only", "bits_per_action", reference="no_text")
    pooled("prior_bits", "all", "bits_per_action", reference="text_previous", music_only=True)
    pooled("prior_bits", "music_only", "bits_per_action", reference="no_text", music_only=True)
    for dial in DIALS:
        pooled("prompt", "phi_text", "hit_" + dial, reference="phi_no_text")
        pooled("prompt", "oracle", "hit_" + dial, reference="phi_text")
        pooled("prompt", "both_guidance", "hit_" + dial, reference="phi_text", seed=0)
    audit["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    audit["source_run"] = source.resolve().name
    intro = ("# Archived evaluation tables\n\n"
             "Source run 67022732. Main keyframe and Gaussian diagnostic rows are archived here. "
             "Use the correction report for interpretation. Retrieval used reference dials. "
             "The point estimates and intervals come from the original output and a CPU report-only aggregation.")
    (args.out / "historical_tables.md").write_text(intro + "\n\n" + "\n\n".join(tables) + "\n")
    (args.out / "historical_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Archived tables written to {args.out}")


if __name__ == "__main__":
    main()
