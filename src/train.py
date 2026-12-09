"""python train.py MODEL EPOCHS : SFT on split=sft. Fixed epochs, no early stopping on val."""
import sys,random,time; from common import *
from PIL import ImageOps
key,E=sys.argv[1],int(sys.argv[2]); out=WORK/f'ckpt_{key}'
if (out/'DONE').exists(): print('done already'); sys.exit()
random.seed(0); torch.manual_seed(0); d=split('sft'); vlm=key!='trocr'; B=int(os.environ.get("BATCH",4 if SMOKE==0 else 2)); ACC=max(1,16//B) if vlm else 2
def aug(f):
    im=image(f); a,sh,s=random.uniform(-4,4),random.uniform(-.15,.15),random.uniform(.9,1.1)
    im=im.rotate(a,fillcolor='white'); return im.transform((512,512),Image.Transform.AFFINE,(s,sh,-256*(s+sh-1),0,s,-256*(s-1)),Image.Resampling.BILINEAR,fillcolor='white')
r=Reader(key); m=r.m
if vlm:
    from peft import LoraConfig,get_peft_model
    m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=r'.*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|visual.*\.qkv)'))
    r.p.tokenizer.padding_side='right'; eos=r.p.tokenizer.eos_token
    for p in m.parameters():
        if p.requires_grad: p.data=p.data.float()
    plen=r.p(text=[r.prompt],images=[prep(image(d.Images[0]))],return_tensors='pt')['input_ids'].shape[1]  # constant: same prompt, same image size
else:
    t=r.p.tokenizer; m.config.decoder_start_token_id=m.config.decoder.decoder_start_token_id;  # native start token; cls is wrong here (loss 9.9 vs 3.8)
    m.config.pad_token_id=t.pad_token_id; m.config.eos_token_id=t.sep_token_id
    for k in('decoder_start_token_id','pad_token_id','eos_token_id'): setattr(m.generation_config,k,getattr(m.config,k))
m.train(); P=[p for p in m.parameters() if p.requires_grad]; print('trainable M',sum(p.numel() for p in P)/1e6)
steps=E*(len(d)//(B*ACC)) or 1; lr=1e-4 if vlm else 3e-5
opt=torch.optim.AdamW(P,lr=lr,weight_decay=.01); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min((s+1)/50,max(.05,1-s/steps)))
sc=torch.amp.GradScaler('cuda',enabled=DEV=='cuda'); t0=time.time(); st=0; bad=0; ls=[]
for e in range(E):
    ix=list(range(len(d))); random.shuffle(ix)
    for j in range(0,len(ix)-B+1,B):
        c=d.iloc[ix[j:j+B]]; ims=[prep(aug(f)) if vlm else aug(f) for f in c.Images]
        if vlm:
            x=r.p(text=[r.prompt+y+eos for y in c.target],images=ims,padding=True,return_tensors='pt'); lab=x['input_ids'].clone(); lab[x['attention_mask']==0]=-100; lab[:,:plen]=-100
        else:
            x=dict(pixel_values=r.p(images=ims,return_tensors='pt').pixel_values); q=r.p.tokenizer(list(c.target),padding=True,return_tensors='pt'); lab=q.input_ids.masked_fill(q.attention_mask==0,-100)[:,1:]
        with torch.autocast(DEV,torch.float16,enabled=DEV=='cuda'): loss=m(**{k:v.to(DEV) for k,v in x.items()},labels=lab.to(DEV)).loss
        if not torch.isfinite(loss):
            bad+=1; opt.zero_grad()
            if bad>20: sys.exit('loss is NaN/inf repeatedly (fp16 overflow) - stopping')
            continue
        sc.scale(loss/ACC).backward(); ls.append(loss.item())
        if (j//B+1)%ACC==0:
            sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); sch.step(); st+=1
            if st%25==0: print(f'{key} ep{e} step{st}/{steps} loss {np.mean(ls[-100:]):.3f} {time.time()-t0:.0f}s',flush=True)
m.save_pretrained(out); (out/'DONE').write_text('ok'); print('saved',out,'mean last loss',np.mean(ls[-50:]),'skipped',bad)
