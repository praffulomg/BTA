import os,re,json,torch,numpy as np,pandas as pd
from pathlib import Path
from PIL import Image
KAG=Path('/kaggle/working').exists()
ROOT=Path(os.environ.get('BTA_DATA','/kaggle/temp/Dataset' if KAG else '../../data_raw/x/Dataset'))
WORK=Path(os.environ.get('BTA_WORK','/kaggle/working' if KAG else '.')); RUNS=WORK/'runs'; RUNS.mkdir(parents=True,exist_ok=True)
if os.environ.get('MPS_FRAC'): torch.mps.set_per_process_memory_fraction(float(os.environ['MPS_FRAC']))
SMOKE=int(os.environ.get('SMOKE','0'))
DEV='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
IDS={'trocr':'microsoft/trocr-base-handwritten','qwen3vl':'Qwen/Qwen3-VL-2B-Instruct','qwen35':'Qwen/Qwen3.5-2B'}
if os.environ.get('BTA_TINY'): IDS.update(qwen3vl=os.environ['BTA_TINY']+'/tiny_qwen3vl',qwen35=os.environ['BTA_TINY']+'/tiny_qwen35')  # local tests only
Q='This is a crop from a handwritten prescription, usually one medicine name. Transcribe the handwritten text. Reply with only the text.'
nz=lambda s:re.sub(r'[^a-z0-9%]+','',str(s).lower())
def image(f,folder='Train_Set',size=512): return Image.open(ROOT/folder/f).convert('RGB').resize((size,size))
def prep(im,W=512,H=256):
    """VLMs: crop to ink, undo the horizontal squash (x2), fit on a fixed canvas. Not used for TrOCR, where it made no difference."""
    a=np.array(im.convert('L'))<160; ys,xs=np.where(a)
    if len(xs): im=im.crop((max(0,xs.min()-12),max(0,ys.min()-12),min(im.width,xs.max()+12),min(im.height,ys.max()+12)))
    w,h=im.width*2,im.height; s=min(W/w,H/h); im=im.resize((max(1,int(w*s)),max(1,int(h*s))),Image.Resampling.BICUBIC)
    o=Image.new('RGB',(W,H),'white'); o.paste(im,((W-im.width)//2,(H-im.height)//2)); return o
def split(name):
    d=pd.read_csv(WORK/'split.csv',keep_default_na=False,dtype={'Text':str,'target':str,'key':str})
    d=d[d.split==name].reset_index(drop=True); return d.head(SMOKE) if SMOKE else d
class Reader:
    """Same interface for TrOCR and the VLMs: read(images) -> strings."""
    def __init__(s,key,ckpt=None):
        s.key=key; s.vlm=key!='trocr'; mid=IDS[key]
        if s.vlm:
            from transformers import AutoProcessor,AutoModelForImageTextToText
            s.p=AutoProcessor.from_pretrained(mid); s.p.tokenizer.padding_side='left'
            s.m=AutoModelForImageTextToText.from_pretrained(mid,dtype=torch.float16)
            if ckpt:
                from peft import PeftModel; s.m=PeftModel.from_pretrained(s.m,ckpt)
            s.prompt=s.p.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':Q}]}],add_generation_prompt=True,tokenize=False,enable_thinking=False)
        else:
            from transformers import TrOCRProcessor,VisionEncoderDecoderModel
            s.p=TrOCRProcessor.from_pretrained(mid); s.m=VisionEncoderDecoderModel.from_pretrained(ckpt or mid,dtype=torch.float32)
        s.m.to(DEV).eval()
    @torch.no_grad()
    def read(s,ims,n=1,temp=0.):
        if s.vlm: ims=[prep(i) for i in ims]
        kw=dict(max_new_tokens=24,num_beams=1,**(dict(do_sample=True,temperature=temp,top_p=1.,top_k=0,num_return_sequences=n) if temp else dict(do_sample=False)))
        with torch.autocast(DEV,torch.float16,enabled=DEV=='cuda'):
            if s.vlm:
                x=s.p(text=[s.prompt]*len(ims),images=ims,padding=True,return_tensors='pt').to(DEV)
                g=s.m.generate(**x,**kw)[:,x['input_ids'].shape[1]:]
            else: g=s.m.generate(s.p(images=ims,return_tensors='pt').pixel_values.to(DEV),**kw)
        t=[q.strip() for q in (s.p.batch_decode(g,skip_special_tokens=True))]
        return [t[i:i+n] for i in range(0,len(t),n)] if n>1 else t
