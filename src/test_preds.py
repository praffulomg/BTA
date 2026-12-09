import sys; from common import *
key,ck=sys.argv[1:3]; fs=sorted(p.name for p in (ROOT/'Test_Set_500').iterdir()); fs=fs[:SMOKE] if SMOKE else fs; r=Reader(key,ck); o=[]; B=16 if DEV=='cuda' else 2
for i in range(0,len(fs),B): o+=r.read([image(f,'Test_Set_500') for f in fs[i:i+B]])
pd.DataFrame(dict(filename=fs,prediction=o)).to_csv(WORK/'test_preds_raw.csv',index=False); print(len(o),'test predictions (no lexicon step yet)')
