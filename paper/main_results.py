import json, collections, sys
from scipy.stats import binomtest
sys.path.insert(0,'/home/user/mt'); from mutrun import RUNS as _R; RUNS={k:_R[k] for k in ('kimi','terra')}
rows=[]
for t,fs in RUNS.items():
    for f in fs:
        for l in open(f):
            r=json.loads(l); rows.append({'tester':t,**{k:r.get(k) for k in ['instance_id','condition','resolved','patch_flagged','locked_in','tests','pass_pg','broken','prompt_tokens','completion_tokens','coverage']},'graded':bool(r.get('test_code')) and 'grade_error' not in r})
CONDS=['C1','C2','C3','C4','C5','X']
tasks={t:set(r['instance_id'] for r in rows if r['tester']==t) for t in RUNS}
common=tasks['kimi']&tasks['terra']
out={}
for scope,ids in [('all',None),('common',common)]:
  for t in RUNS:
    for c in CONDS:
      s=[r for r in rows if r['tester']==t and r['condition']==c and (ids is None or r['instance_id'] in ids)]
      w=[r for r in s if r['resolved']==0]; k=[r for r in s if r['resolved']==1]
      out[f'{scope}|{t}|{c}']=dict(n_wrong=len(w),caught=sum(bool(r['patch_flagged']) for r in w),n_right=len(k),fa=sum(bool(r['patch_flagged']) for r in k),
        locked=sum((r['locked_in'] or 0)>0 for r in w), tests=round(sum(r['tests'] or 0 for r in s)/len(s),2), ptok=round(sum(r['prompt_tokens'] or 0 for r in s)/len(s)),
        ungraded=sum(not r['graded'] for r in s))
# paired McNemar exact
def pair(t,a,b,ids=None):
  m={(r['instance_id'],r['condition']):bool(r['patch_flagged']) for r in rows if r['tester']==t and r['resolved']==0 and (ids is None or r['instance_id'] in ids)}
  insts={i for i,_ in m}
  ab=sum(m.get((i,a),False) and not m.get((i,b),False) for i in insts); ba=sum(m.get((i,b),False) and not m.get((i,a),False) for i in insts)
  p=binomtest(ab,ab+ba,0.5).pvalue if ab+ba else 1
  return dict(a_only=ab,b_only=ba,p=round(p,4))
P={}
for t in RUNS:
  for a,b in [('C2','C1'),('C3','C2'),('C4','C2'),('C5','C2'),('C5','X'),('C3','X'),('X','C2'),('C3','C1'),('C5','C1')]:
    P[f'{t}|{a}>{b}']=pair(t,a,b)
json.dump({'tasks':{t:len(v) for t,v in tasks.items()},'common':len(common),'by_cond':out,'paired':P},open('main_results.json','w'),indent=1)
for k,v in out.items(): print(k,v)
for k,v in P.items(): print(k,v)
