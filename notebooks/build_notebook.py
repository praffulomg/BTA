import nbformat as nbf, pathlib
s=pathlib.Path(__file__).resolve().parent.parent/'src'; C=[]; md=lambda x:C.append(nbf.v4.new_markdown_cell(x)); code=lambda x:C.append(nbf.v4.new_code_cell(x))
md("""# BTA assessment: reading handwritten medicine names
**Before running:** Settings → Accelerator **GPU T4 x2**, Internet **On**. Then **Save Version → Save & Run All**.

Order: quick test → zero-shot comparison → fine-tuning → comparison table → RL evidence → test predictions.

- **Validation** is whole blocks of neighbouring image IDs, since neighbours may share a writer. Test IDs don't overlap training IDs.
- **A separate `rl` split** is kept out of fine-tuning, so RL headroom isn't measured on memorised images.
- **Model choice rule, fixed in advance:** highest `exact - harm` on validation. *Harm* is a wrong answer that is another name in the list.
- **The zip includes `Test_Label_500.csv`.** It is never extracted or used.
- **No medicine list was in the zip**, so training labels stand in for it when measuring harm.""")
code("!pip install -q transformers==5.27.0 peft accelerate rapidfuzz imagehash sentencepiece\n!pip uninstall -q -y torchao  # Kaggle ships an old version that breaks PEFT; unused here")
code("""import os,sys,subprocess,json,shutil,torch
from pathlib import Path
KAG=Path('/kaggle/working').exists(); WORK=Path('/kaggle/working' if KAG else os.environ['BTA_WORK']); SRC=WORK/'src'; SRC.mkdir(parents=True,exist_ok=True)
NG=torch.cuda.device_count(); print('GPUs:',[torch.cuda.get_device_name(i) for i in range(NG)])
if KAG: assert NG, 'No GPU: Settings > Accelerator > GPU T4 x2'
def run(*cmds,**env):
    "Run scripts, one per GPU in parallel; stop loudly if any fails."
    k=max(NG,1)
    for i in range(0,len(cmds),k):
        ps=[]
        for g,c in enumerate(cmds[i:i+k]):
            log=WORK/('log_'+'_'.join(c.split()[:2]).replace('.py','').replace('/','')+'.txt')
            ps.append((c,log,subprocess.Popen([sys.executable,*c.split()],cwd=SRC,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'TOKENIZERS_PARALLELISM':'false',**env},stdout=open(log,'w'),stderr=subprocess.STDOUT)))
        fail=[]
        for c,log,p in ps:
            p.wait(); L=log.read_text().splitlines(); print('---',c,'OK' if p.returncode==0 else 'FAILED'); print('\\n'.join(x[:400] for x in L[-(3 if p.returncode==0 else 25):]))
            if p.returncode: fail.append(c)
        if fail: raise RuntimeError(f'Failed: {fail}')""")
for n in ('common','data','evaluate','train','report','rl_evidence','test_preds'): code(f"src_{n} = r'''{(s/(n+'.py')).read_text()}'''\n(SRC/'{n}.py').write_text(src_{n});" if "'''" not in (s/(n+'.py')).read_text() else 1/0)
md("## 1. Data and splits"); code("os.environ.setdefault('BTA_DATA_URL', '')  # paste the direct-download link of the assessment zip here\nrun('data.py')")
md("## 2. Quick test\nEvery stage on 8 images. If something is broken, it fails here instead of an hour in. Scores here mean nothing.")
code("""qd=Path('/kaggle/temp/quick') if KAG else WORK/'quick'; qd.mkdir(parents=True,exist_ok=True); shutil.copy(WORK/'split.csv',qd)
q=dict(SMOKE='8',BTA_WORK=str(qd))
run('train.py trocr 1','train.py qwen3vl 1',**q)
run(f'evaluate.py trocr trocr_sft {qd}/ckpt_trocr',f'evaluate.py qwen3vl qwen3vl_sft {qd}/ckpt_qwen3vl',**q)
run(f'rl_evidence.py qwen3vl {qd}/ckpt_qwen3vl',f'test_preds.py trocr {qd}/ckpt_trocr',**q)
shutil.rmtree(qd); print('QUICK TEST PASSED')""")
md("## 3. Zero-shot comparison"); code("run('evaluate.py qwen3vl qwen3vl_zeroshot','evaluate.py qwen35 qwen35_zeroshot','evaluate.py trocr trocr_zeroshot')\nrun('report.py')")
md("## 4. Fine-tune TrOCR and the better zero-shot VLM"); code("""import pandas as pd
t=pd.read_csv(WORK/'comparison.csv'); vlm=t[t.model.isin(['qwen3vl_zeroshot','qwen35_zeroshot'])].iloc[0].model.split('_')[0]; print('VLM to fine-tune:',vlm)
run(f'train.py {vlm} 3','train.py trocr 8')
run(f'evaluate.py {vlm} {vlm}_sft {WORK}/ckpt_{vlm}',f'evaluate.py trocr trocr_sft {WORK}/ckpt_trocr')
run('report.py'); pd.read_csv(WORK/'comparison.csv')""")
md("## 5. RL evidence and test predictions\n`mixed_reward` is the share of images whose 8 samples earn different rewards. If it's near 0, RL has nothing to learn from.")
code("""t=pd.read_csv(WORK/'comparison.csv'); best=t[t.model.str.endswith('_sft')].iloc[0].model.split('_')[0]; print('CHOSEN:',best)
run(f'rl_evidence.py {best} {WORK}/ckpt_{best}',f'test_preds.py {best} {WORK}/ckpt_{best}')""")
md("## 6. Package\nDownload **bta_results.zip** from the Output tab.")
code("""import zipfile
(WORK/'CHOSEN.txt').write_text(best)
with zipfile.ZipFile(WORK/'bta_results.zip','w') as z:
    for f in [*WORK.glob('*.csv'),*WORK.glob('log_*.txt'),WORK/'CHOSEN.txt',*(WORK/'runs').glob('*'),*(WORK/f'ckpt_{best}').rglob('*')]:
        if f.is_file(): z.write(f,f.relative_to(WORK))
print('ALL DONE: download bta_results.zip',round((WORK/'bta_results.zip').stat().st_size/1e6),'MB')""")
n=nbf.v4.new_notebook(cells=C); n.metadata.kernelspec=dict(name='python3',display_name='Python 3',language='python'); n.metadata.language_info=dict(name='python'); nbf.validate(n); nbf.write(n,str(pathlib.Path(__file__).resolve().parent/'bta_kaggle.ipynb'))
