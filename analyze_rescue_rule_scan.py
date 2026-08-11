import csv, math
from pathlib import Path

def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def k(r): return '|'.join([r['dataset'],r['patient_id'],r['video_id'],r['object_class'],str(r['frame_idx'])])
def fl(x,d=math.nan):
    try: return float(x)
    except Exception: return d

sam={k(r):r for r in read('reports/camus_hard3_sam2_candidate_oracle_selective_memory.csv')}
mot={k(r):r for r in read('reports/camus_hard3_motion_candidate_oracle_selective_memory_gated.csv')}
ev=read(r'G:\MedSAM2-research\predictions_hard3_all_classes\hybrid_selective_memory075\gate_events.csv')
rows=[]
for e in ev:
    kk=k(e); s=sam.get(kk); m=mot.get(kk)
    if not s: continue
    primary=fl(s.get('primary_dice'))
    rows.append(dict(key=kk,gate=e.get('gate_state',''),obj=e.get('object_class',''),assistant_iou=fl(e.get('assistant_iou')),prev_iou=fl(e.get('prev_iou')),area_ratio=fl(e.get('area_ratio')),center_jump=fl(e.get('center_jump_normalized')),reloc_iou=fl(e.get('relocated_vs_medsam2_iou')),score_m=fl(e.get('candidate_score_medsam2')),score_s=fl(e.get('candidate_score_sam2')),score_r=fl(e.get('candidate_score_relocated_stable')),sam_gain=fl(s.get('assistant_dice'))-primary,rel_gain=(fl(m.get('relocated_dice'))-primary) if m else math.nan))
scans=[]
# SAM2: only use causal disagreement/risk features
for ai in [0.55,0.6,0.65,0.7,0.75,0.8,0.85]:
  for pi in [0.90,0.94,0.96,0.98,0.99]:
    sel=[r for r in rows if r['gate']=='yellow' and r['assistant_iou']<=ai and r['prev_iou']>=pi]
    if sel:
      gain=sum(r['sam_gain'] for r in sel); scans.append(dict(kind='sam2',rule=f'yellow assistant_iou<={ai} prev_iou>={pi}',n=len(sel),gain=gain,mean_gain=gain/len(sel),pos=sum(r['sam_gain']>0.01 for r in sel),neg=sum(r['sam_gain']<-0.01 for r in sel)))
# relocated: stable relocation, disagreement but primary smooth
for ai in [0.55,0.6,0.65,0.7,0.75,0.8]:
  for ri in [0.90,0.93,0.95,0.97,0.99]:
    sel=[r for r in rows if r['gate']=='yellow' and not math.isnan(r['rel_gain']) and r['assistant_iou']<=ai and r['reloc_iou']>=ri]
    if sel:
      gain=sum(r['rel_gain'] for r in sel); scans.append(dict(kind='relocated',rule=f'yellow assistant_iou<={ai} reloc_iou>={ri}',n=len(sel),gain=gain,mean_gain=gain/len(sel),pos=sum(r['rel_gain']>0.01 for r in sel),neg=sum(r['rel_gain']<-0.01 for r in sel)))
scans.sort(key=lambda r:(r['gain'], -r['neg'], -r['n']), reverse=True)
out='reports/camus_hard3_rescue_rule_scan.csv'
with open(out,'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['kind','rule','n','gain','mean_gain','pos','neg']); w.writeheader(); w.writerows(scans)
print('SUMMARY best=' + (str(scans[0]) if scans else 'none') + ' wrote=' + out)
