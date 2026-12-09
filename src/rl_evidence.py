"""python rl_evidence.py MODEL CKPT : 8 samples/image on the 'rl' split (unseen by SFT). RL can only learn where samples disagree in reward."""
import sys; from common import *
key,ck=sys.argv[1:3]; d=split('rl').head(300); r=Reader(key,ck); lex=set(pd.read_csv(WORK/'split.csv',keep_default_na=False).Text.map(nz)); rows=[]; B=4 if DEV=='cuda' else 1
for i in range(0,len(d),B):
    c=d.iloc[i:i+B]; ims=[image(f) for f in c.Images]; g=r.read(ims); s=r.read(ims,n=8,temp=1.)
    rows+=[dict(f=x.Images,y=x.Text,seen=bool(x.seen),greedy=a,samples=b) for (_,x),a,b in zip(c.iterrows(),g,s)]
(RUNS/f'samples_{key}.jsonl').write_text('\n'.join(map(json.dumps,rows)))
ok=np.array([[nz(q)==nz(x['y']) for q in x['samples']] for x in rows]); hm=np.array([[nz(q)!=nz(x['y']) and nz(q) in lex for q in x['samples']] for x in rows])
R=ok*1.-hm*1.; print(dict(n=len(rows),greedy=np.mean([nz(x['greedy'])==nz(x['y']) for x in rows]),sample_acc=ok.mean(),any_of_8=ok.any(1).mean(),mixed_reward=(R.std(1)>0).mean(),harm=hm.mean()))
