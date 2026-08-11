import csv, math
from collections import Counter
from pathlib import Path

def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def key(r): return '|'.join([r['dataset'],r['patient_id'],r['video_id'],r['object_class'],str(r['frame_idx'])])
def f(x):
    try: return float(x)
    except Exception: return math.nan

def write(p,rows):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]) if rows else ['empty']
    with open(p,'w',encoding='utf-8',newline='') as g:
        w=csv.DictWriter(g,fields); w.writeheader(); w.writerows(rows)

med=read(r'G:\MedSAM2-research\results_hard3_all_classes\medsam2\frame_metrics.csv')
sam={key(r):r for r in read(r'reports\camus_hard3_sam2_candidate_oracle_selective_memory.csv')}
mot={key(r):r for r in read(r'reports\camus_hard3_motion_candidate_oracle_selective_memory_gated.csv')}
rows=[]
for r in med:
    md=f(r['dice'])
    if not md < 0.8: continue
    k=key(r); s=sam.get(k,{}); m=mot.get(k,{})
    sd=f(s.get('assistant_dice','')); rd=f(m.get('relocated_dice',''))
    best='medsam2'; bd=md
    if not math.isnan(sd) and sd>bd: best='sam2'; bd=sd
    if not math.isnan(rd) and rd>bd: best='relocated_stable'; bd=rd
    rows.append(dict(dataset=r['dataset'],patient_id=r['patient_id'],video_id=r['video_id'],object_class=r['object_class'],frame_idx=r['frame_idx'],medsam2_dice=md,gate_state=s.get('gate_state',''),reason_codes=s.get('reason_codes',''),sam2_dice=s.get('assistant_dice',''),relocated_dice=m.get('relocated_dice',''),best_candidate=best,best_candidate_dice=bd,best_gain=bd-md,recoverable_001=bd>=md+0.01,recoverable_005=bd>=md+0.05,assistant_iou=s.get('primary_assistant_iou',''),relocated_shift_dy=m.get('relocated_shift_dy',''),relocated_shift_dx=m.get('relocated_shift_dx','')))
rows.sort(key=lambda r:(r['medsam2_dice'],-r['best_gain']))
out='reports\\camus_hard3_medsam2_lowdice_candidate_recoverability.csv'
write(out,rows)
for col in ['object_class','patient_id','gate_state','best_candidate']:
    gs=[]
    for name in sorted(set(str(r[col]) for r in rows)):
        sub=[r for r in rows if str(r[col])==name]
        gs.append({col:name,'n_frames':len(sub),'medsam2_mean':sum(r['medsam2_dice'] for r in sub)/len(sub),'oracle_mean':sum(r['best_candidate_dice'] for r in sub)/len(sub),'mean_gain':sum(r['best_gain'] for r in sub)/len(sub),'recoverable_001':sum(r['recoverable_001'] for r in sub),'recoverable_005':sum(r['recoverable_005'] for r in sub)})
    write(out.replace('.csv',f'.by_{col}.csv'),gs)
rec1=sum(r['recoverable_001'] for r in rows); rec5=sum(r['recoverable_005'] for r in rows); gain=sum(r['best_gain'] for r in rows)/len(rows) if rows else math.nan
print('SUMMARY lowdice=%d recoverable_001=%d recoverable_005=%d mean_best_gain=%.6f best=%s'%(len(rows),rec1,rec5,gain,dict(Counter(r['best_candidate'] for r in rows))))
