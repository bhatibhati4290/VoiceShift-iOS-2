"""Private single-speaker RVC v2 training and VoiceShift 7 export. Run inside a fresh pinned RVC checkout."""
import sys, os, subprocess, json, hashlib, math, shutil
from pathlib import Path
import numpy as np, soundfile as sf, torch, faiss
from scipy.signal import butter,sosfilt
from huggingface_hub import hf_hub_download
from infer.lib.rmvpe import RMVPE
from content7 import Encoder

root=Path(sys.argv[1]).resolve()
dest=Path(sys.argv[2]).resolve()
test='--smoke' in sys.argv
torch.set_num_threads(2)
faiss.omp_set_num_threads(2)
gpu=torch.cuda.is_available()
if not test and not gpu: raise RuntimeError('Enable a GPU accelerator in Kaggle and restart.')
if dest.exists(): raise RuntimeError('Download or rename the existing model before a new run.')
folder=Path('logs/MyVoice')
folder.mkdir(parents=True,exist_ok=False)
Path('assets/weights').mkdir(parents=True,exist_ok=True)
device='cuda:0' if gpu else 'cpu'
clips=[]
seen=set()
for path in sorted(root.rglob('*')):
    if not path.is_file() or path.suffix.lower() not in {'.wav','.mp3','.flac','.m4a','.ogg','.aac'}: continue
    audio=subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-protocol_whitelist','file,pipe','-i',str(path),'-t','1200','-ac','1','-ar','40000','-f','f32le','pipe:1'],stdout=subprocess.PIPE,check=True)
    key=hashlib.sha256(audio.stdout).digest()
    if key in seen: continue
    seen.add(key)
    x=np.frombuffer(audio.stdout,dtype='<f4')
    if not len(x) or not np.isfinite(x).all() or np.mean(abs(x)>.995)>.02: continue
    x=sosfilt(butter(4,48,'highpass',fs=40000,output='sos'),x).astype('float32')
    for start in range(0,len(x),120000):
        block=x[start:start+120000]
        if len(block)<72000: continue
        peak=np.max(abs(block))
        rms=np.sqrt(np.mean(block[:len(block)//800*800].reshape(-1,800)**2,axis=1))
        if peak<.003 or (rms>max(.0006,peak*.02)).mean()<.36: continue
        clips.append(block*(.82/peak))
    if len(clips)>=400: break
clips=clips[:400]
seconds=sum(map(len,clips))/40000
print('Accepted',len(clips),'segments,',round(seconds,1),'seconds before pitch checks.',flush=True)
if not clips or (not test and seconds<15): raise RuntimeError('Attach more clear, uncompressed speech. Aim for 10–20 minutes.')
if test: clips=clips[:1]
if seconds<300: print('Short dataset: experimental output. More distinct speech will help.',flush=True)
def get(filename):
    return hf_hub_download('lj1995/VoiceConversionWebUI',filename,revision='e6d0c1a17da07c33557852f9dfa2bd44cc75737d')
G=get('pretrained_v2/f0G40k.pth')
D=get('pretrained_v2/f0D40k.pth')
enc=Encoder().net.eval().to(device)
pitch=RMVPE(get('rmvpe.pt'),is_half=False,device=device)
from scipy.signal import resample_poly
rows=[]
bank=[]
pitches=[]
with torch.no_grad():
    for i,x in enumerate(clips):
        raw=resample_poly(x,2,5).astype('float32')
        f0=pitch.infer_from_audio(raw,thred=.03)
        if np.count_nonzero(f0)<25: continue
        pitches.extend(f0[f0>0].tolist())
        mel=1127*np.log1p(f0/700)
        lo,hi=[1127*math.log1p(h/700) for h in (50,1100)]
        coarse=np.rint(np.clip((mel-lo)*254/(hi-lo)+1,1,255)).astype('int64')
        wav=torch.from_numpy(raw)[None].to(device)
        feat=enc.extract_features(wav,num_layers=12)[0][-1][0].cpu().numpy()
        assert feat.shape[1]==768 and np.isfinite(feat).all()
        files=[str(folder/f'{i}.{s}') for s in ['wav','feat.npy','coarse.npy','pitch.npy']]
        sf.write(files[0],x,40000,subtype='PCM_16')
        for name,data in zip(files[1:],[feat,coarse,f0]): np.save(name,data)
        rows.append('|'.join(files+['0']))
        bank.append(feat)
if not rows or (not test and len(rows)<5): raise RuntimeError('Too little voiced speech. Add more clean recordings.')
print('Voiced segments',len(rows),'Suggested target pitch',round(np.median(pitches)),'Hz',flush=True)
del enc,pitch
torch.cuda.empty_cache()
data=np.ascontiguousarray(np.concatenate(bank),dtype=np.float32)
clusters=max(8,min(2048,len(data)//42))
index=faiss.index_factory(768,f'IVF{clusters},Flat')
index.train(data)
index.add(data)
faiss.write_index(index,'voice.index')
(folder/'filelist.txt').write_text('\n'.join(rows))
config=json.loads(Path('configs/v1/40k.json').read_text())
config['train']['fp16_run']=False
(folder/'config.json').write_text(json.dumps(config))
trainer=Path('infer/modules/train/train.py')
src=trainer.read_text().replace('num_workers=4,','num_workers=0,').replace('persistent_workers=True,','persistent_workers=False,').replace('prefetch_factor=8,','').replace('os._exit(2333333)','os._exit(0)').replace('if global_step % hps.train.log_interval == 0:', 'if False:').replace('children[i].join()', 'children[i].join()\n        if children[i].exitcode: raise RuntimeError("training worker failed")')
trainer.write_text(src)
epochs=1 if test else min(60,max(12,round(800/max(1,math.ceil(len(rows)/2)))))
print('Training epochs',epochs,flush=True)
subprocess.run([sys.executable,str(trainer),'-e','MyVoice','-sr','40k','-f0','1','-bs','1' if test else '2','-g','0','-te',str(epochs),'-se',str(epochs+1),'-pg',G,'-pd',D,'-l','1','-c','0','-sw','0','-v','v2'],check=True)
subprocess.run([sys.executable,'export_rvc7.py','assets/weights/MyVoice.pth','voice.index','checked.onnx'],check=True)
shutil.copyfile('checked.onnx',dest)
print('PASS trained model',dest,dest.stat().st_size,flush=True)
