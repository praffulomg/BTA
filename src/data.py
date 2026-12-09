"""Download data, build splits. Test_Label_500.csv ships in the zip by mistake; it is never extracted."""
import zipfile, urllib.request, os
from pathlib import Path
import pandas as pd, numpy as np, imagehash
from PIL import Image
from common import ROOT, WORK, nz
if not (ROOT/'Train_Label.csv').exists():
    url=os.environ['BTA_DATA_URL']  # direct-download link to the assessment zip (not committed)
    ROOT.parent.mkdir(parents=True,exist_ok=True); z=ROOT.parent/'d.zip'; urllib.request.urlretrieve(url,z)
    with zipfile.ZipFile(z) as f: f.extractall(ROOT.parent,[n for n in f.namelist() if 'Test_Label' not in n])
    os.remove(z)
d=pd.read_csv(ROOT/'Train_Label.csv',dtype=str,keep_default_na=False)
d['id']=d.Images.str.extract(r'(\d+)')[0].astype(int); d['block']=d.id//50
b=np.array(sorted(d.block.unique())); np.random.default_rng(0).shuffle(b)
k=round(len(b)*.15); val,pool=set(b[:k]),set(b[k:2*k])   # val: compare models. rl: never seen by SFT, used for RL-headroom evidence
d['split']=np.where(d.block.isin(val),'val',np.where(d.block.isin(pool),'rl','sft'))
d['ph']=[str(imagehash.phash(Image.open(ROOT/'Train_Set'/f),hash_size=12)) for f in d.Images]
d.loc[(d.split!='val')&d.ph.isin(d[d.split=='val'].ph),'split']='drop'
d.loc[(d.split=='sft')&d.ph.isin(d[d.split=='rl'].ph),'split']='drop'
d['key']=d.Text.map(nz)
canon=d[d.split=='sft'].groupby('key').Text.agg(lambda s:s.value_counts().index[0])  # one spelling/casing per name
d['target']=d.key.map(canon).fillna(d.Text); d['seen']=d.key.isin(set(d[d.split=='sft'].key))
d.drop(columns='ph').to_csv(WORK/'split.csv',index=False)
print(d.split.value_counts().to_dict(),'| val labels seen in SFT: %.2f'%d[d.split=='val'].seen.mean())
