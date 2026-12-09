"""python evaluate.py MODEL TAG [CKPT] : greedy predictions on val. Skips if already done."""
import sys; from common import *
key,tag=sys.argv[1:3]; ck=sys.argv[3] if len(sys.argv)>3 else None
out=RUNS/f'{tag}.jsonl'; d=split('val')
if out.exists(): print('done already',tag); sys.exit()
r=Reader(key,ck); rows=[]; B=16 if DEV=='cuda' else 2
for i in range(0,len(d),B):
    c=d.iloc[i:i+B]
    for (_,x),p in zip(c.iterrows(),r.read([image(f) for f in c.Images])): rows.append(dict(f=x.Images,y=x.Text,seen=bool(x.seen),block=int(x.block),p=p))
if len({x['p'] for x in rows})<min(len(rows),10)//3: sys.exit(f'{tag}: nearly all outputs identical, likely fp16 overflow: {rows[0]}')
out.write_text('\n'.join(map(json.dumps,rows))); print(tag,len(rows),[(x['y'],x['p']) for x in rows[:6]])
