"""harm = wrong AND a different name in the list (what a pharmacist cannot catch). Lists: train labels are a stand-in lexicon."""
from common import *
from rapidfuzz.distance import Levenshtein as L
a=pd.read_csv(WORK/'split.csv',keep_default_na=False); lex=set(a.Text.map(nz)); rng=np.random.default_rng(0); T=[]
for f in sorted(RUNS.glob('*.jsonl')):
    if f.name.startswith(('samples','test')): continue
    r=pd.DataFrame(map(json.loads,f.read_text().splitlines())); y,p=r.y.map(nz),r.p.map(nz); r['ok']=y==p; r['harm']=~r.ok&p.isin(lex)
    cer=sum(map(L.distance,y,p))/y.str.len().sum(); bl=[g.ok.values for _,g in r.groupby('block')]
    bs=[np.concatenate([bl[i] for i in rng.integers(0,len(bl),len(bl))]).mean() for _ in range(1000)]
    T.append(dict(model=f.stem,n=len(r),exact=r.ok.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),harm=r.harm.mean(),CER=cer,exact_seen=r[r.seen].ok.mean(),exact_unseen=r[~r.seen].ok.mean(),choose=r.ok.mean()-r.harm.mean()))
T=pd.DataFrame(T).sort_values('choose',ascending=False).round(3); print(T.to_string(index=False)); T.to_csv(WORK/'comparison.csv',index=False)
