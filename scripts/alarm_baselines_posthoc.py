"""POST-HOC check, added after the pre-registered run of scripts/alarm_baselines.py: the
level monitor with its own threshold per sensor (largest value per sensor on the 50
calibration machines) instead of one shared threshold. This can only make the baseline
stronger. Writes results/alarm_baselines_posthoc.json. ALL DATA SIMULATED."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import alarm_baselines as ab, stale_fix as sf
from stress_round3 import r2_half
def lev(seed, ch, change=sf.CHANGE, r2=sf.R2): return ab.stats(seed, ch, change, r2)["levels_window"]
cal = Parallel(n_jobs=-1)(delayed(lev)(s, False) for s in range(4000, 4050))
thr = np.max([c.max().to_numpy() for c in cal], axis=0)
print(dict(zip(cal[0].columns, np.round(thr,2))))
def first(s):
    over=(s.to_numpy()>thr).any(axis=1)
    if not over.any(): return None, None
    i=int(np.argmax(over)); return sf.TRAIN+int(s.index[i]), str(s.columns[np.argmax(s.to_numpy()[i]/thr)])
out={}
for name,(r2,chs,ncs) in {"full":(sf.R2,range(3000,3100),range(5000,5100)),"half":(r2_half(),range(8000,8100),range(8500,8600))}.items():
    rc=Parallel(n_jobs=-1)(delayed(lev)(s,True,sf.CHANGE,r2) for s in chs)
    rn=Parallel(n_jobs=-1)(delayed(lev)(s,False,sf.CHANGE,r2) for s in ncs)
    a=[first(s) for s in rc]; b=[first(s) for s in rn]
    caught=[t-sf.CHANGE for t,_ in a if t is not None and t>=sf.CHANGE]
    named={}
    for t,n in a:
        if t is not None and t>=sf.CHANGE: named[n]=named.get(n,0)+1
    out[name]={"caught":len(caught),"false_before":sum(t is not None and t<sf.CHANGE for t,_ in a),"false_unchanged":sum(t is not None for t,_ in b),"delay_median":float(np.median(caught)) if caught else None,"named_first":named}
    print(name,out[name],flush=True)
json.dump({"data": "SIMULATED", "note": __doc__.strip(), "thresholds":dict(zip(cal[0].columns,thr.tolist())),"results":out},open(ROOT / "results" / "alarm_baselines_posthoc.json", "w"))
