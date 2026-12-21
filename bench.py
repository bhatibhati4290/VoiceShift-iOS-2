import numpy as np, subprocess, time, os, requests, hashlib
from scipy.io import wavfile
from scipy.signal import resample_poly
import onnxruntime as ort
def speak(lang,line):
    subprocess.run(['espeak-ng','-v',lang,'-s','145','-w','s.wav',line],check=True)
    sr,x=wavfile.read('s.wav')
    return resample_poly(x.astype('f')/32768,16000,sr).astype('f')
def report(*args):print('RESULT',*args)
def get(url,name):
    subprocess.run(['curl','-fsSL','--retry','3',url,'-o',name],check=True)
    return name
repo='TigreGotico/voiceclonnx-knn-vc'
def model(name):
    path=get('https://huggingface.co/'+repo+'/resolve/main/'+name,name)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    s=ort.InferenceSession(path,opts,providers=['CPUExecutionProvider'])
    report(name,hashlib.sha256(open(path,'rb').read()).hexdigest(),[(v.name,v.shape) for v in s.get_inputs()+s.get_outputs()])
    return s
import torch,sys
torch.set_num_threads(2)
sys.path.insert(0,'official')
from hifigan.models import Generator
from hifigan.utils import AttrDict
from wavlm.WavLM import WavLM,WavLMConfig
import json
def checkpoint(name):
    return torch.load(get('https://github.com/bshall/knn-vc/releases/download/v0.1/'+name,name),map_location='cpu',weights_only=True)
cfg=AttrDict(json.load(open('official/hifigan/config_v1_wavlm.json')))
voc=Generator(cfg)
voc.load_state_dict(checkpoint('prematch_g_02500000.pt')['generator'])
voc.eval()
voc.remove_weight_norm()
ck=checkpoint('WavLM-Large.pt')
enc=WavLM(WavLMConfig(ck['cfg']))
enc.load_state_dict(ck['model'])
del ck
enc.eval()
@torch.inference_mode()
def encode(x):
    return enc.extract_features(torch.from_numpy(x[None]),output_layer=6,ret_layer_results=False)[0][0].numpy()
def norm(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-7)
def convert(x):
    q=encode(x)
    idx=np.argpartition(-(norm(q)@bank.T),3,axis=1)[:,:4]
    h=ref[idx].mean(1)
    with torch.inference_mode():
        return voc(torch.from_numpy(h[None])).squeeze().numpy()
def read(name):
    path=get('https://raw.githubusercontent.com/bshall/knn-vc/master/egs/'+name+'.wav',name+'.wav')
    sr,x=wavfile.read(path)
    return resample_poly(x.astype('f'),16000,sr)
en=speak('en-us','Please send me a text after the meeting. I will write you a letter tomorrow.')
hi=speak('hi','हम बोल नहीं पाते हम लिख के बता देंगे हम टेक्स्ट पे लिख देंगे हम लव लेटर लिख देंगे')
mix=speak('hi','कल मीटिंग के बाद मुझे टेक्स्ट कर देना प्लीज। मेरी आवाज आ रही है क्या')
import soundfile as sf, io, pyarrow.parquet as pq
path=get('https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/main/clean/validation-00000-of-00001.parquet','lib.parquet')
rows=pq.read_table(path).to_pylist()
clips=[sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32')[0] for r in rows if r['speaker_id']==rows[0]['speaker_id']]
target=np.concatenate(clips)[:400000]
assert len(target)==400000
report('LibriSpeech speaker',rows[0]['speaker_id'])
t=time.perf_counter()
ref=encode(target);bank=norm(ref)
report('target',len(target)/16000,ref.shape,time.perf_counter()-t)

import io, re, pyarrow.parquet as pq, traceback
from rapidfuzz.distance import Levenshtein
# Public evaluation only. CoSHE by Soket Labs, Trelis CoSHE-500 CC BY-NC 4.0.
# No evaluation samples used in training or uploaded.
def samples(repo,count):
    url='https://huggingface.co/datasets/'+repo
    files=requests.get('https://huggingface.co/api/datasets/'+repo,timeout=20).json()['siblings']
    paths=['hi_in/test-00000-of-00001.parquet'] if repo=='google/fleurs' else [f['rfilename'] for f in files if f['rfilename'].endswith('.parquet')]
    report(repo,paths[:2])
    path=get(url+('/resolve/fdd74f7cdf01fc7641ab3072b6a38d364b3667f6/' if repo=='google/fleurs' else '/resolve/main/')+paths[0],'ds.parquet')
    rows=next(pq.ParquetFile(path).iter_batches(batch_size=count)).to_pylist()
    for row in rows:
        audio=next(v for v in row.values() if isinstance(v,dict) and v.get('bytes'))
        x,sr=sf.read(io.BytesIO(audio['bytes']),dtype='float32')
        if x.ndim>1:x=x.mean(1)
        x=resample_poly(x,16000,sr).astype('f')
        txt=max((s for s in row.values() if isinstance(s,str) and re.search('[ऀ-ॿ]',s)),key=len,default='')
        if txt:yield x,txt
def project(q):
    idx=np.argpartition(-(norm(q)@bank.T),3,axis=1)[:,:4]
    return ref[idx].mean(1)
def session(path):
    o=ort.SessionOptions();o.intra_op_num_threads=2
    return ort.InferenceSession(path,o,providers=['CPUExecutionProvider'])
def infer(s,x):return s.run(None,{s.get_inputs()[0].name:x[None].astype('f')})[0].squeeze()
def corr(a,b):return round(float(np.corrcoef(a.ravel(),b.ravel())[0,1]),5)
decoder=None
def decode(h):
    with torch.no_grad():return voc(torch.from_numpy(h[None])).numpy().ravel()
# Tiny causal student trained only on generated speech. Held-out signals never train it.
import torch.nn as nn
torch.manual_seed(7)
def front(x):
    w=torch.from_numpy(x).unfold(0,400,320)
    return (torch.fft.rfft(w*torch.hann_window(400)).abs()*10).log1p()
class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.Sequential(nn.Linear(201,128),nn.GELU())
        self.rnn=nn.GRU(128,128,batch_first=True)
        self.post=nn.Linear(128,1024)
    def forward(self,x):
        return self.post(self.rnn(self.pre(x))[0])
student=Student()
optim=torch.optim.AdamW(student.parameters(),lr=.003)
train=[]
for lang,phrase in [('hi','आज सुबह पार्क में जाकर मैंने देखा कि चार बच्चे खेल रहे थे। घर चलो और खाना खाओ। समय पर वापस आना।'),('en-us','The brown dog ran down the road to see the farmer. Take some music along when you walk through the garden. We need to leave in the morning.')]:
    for variant in ['','+f2','+m3']:
        x=speak(lang+variant,phrase)
        train.append((front(x),torch.from_numpy(encode(x))))
def similarity(a,b):return nn.functional.cosine_similarity(a,b).mean()
def check():
    with torch.no_grad():
        return [round(similarity(student(front(x)),torch.from_numpy(encode(x))).item(),3) for x in [en,hi,mix]]
initial=check()
for epoch in range(12):
    for x,y in train:
        loss=1-similarity(student(x),y)
        optim.zero_grad();loss.backward();optim.step()
report('student parameters / cosine before after',sum(p.numel() for p in student.parameters()),initial,check())
mean=torch.cat([y for _,y in train]).mean(0)
def predict(x):
    with torch.no_grad():return student(front(x)).numpy()
def neighbors(q,b):return np.argpartition(-(norm(q)@b.T),3,axis=1)[:,:4]
def retrieve(q,b,v):return v[neighbors(q,b)].mean(1)
def overlap(x):
    a=neighbors(encode(x),bank);b=neighbors(predict(x),bank)
    return round(np.mean([len(set(i)&set(j))/4 for i,j in zip(a,b)]),3)
report('student neighbor agreement',overlap(en),overlap(hi),overlap(mix))
torch.save(student.state_dict(),'student.pt')
multi=None
try:
    from transformers import AutoModel
    m=AutoModel.from_pretrained('utter-project/mHuBERT-147').eval()
    @torch.inference_mode()
    def feat(x):
        u=torch.from_numpy(x)
        return m(((u-u.mean())/(u.std()+1e-6))[None],output_hidden_states=True).hidden_states[9][0].numpy()
    mb=norm(feat(target))
    assert len(mb)==len(ref)
    def multilingual(x):
        return retrieve(feat(x),mb,ref)
    multi=multilingual
    report('multilingual bank',mb.shape)
except Exception:traceback.print_exc()

from faster_whisper import WhisperModel
asr=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=3)
def words(txt):return re.sub('[^a-z0-9ऀ-ॣ०-ॿ ]',' ',txt.lower()).split()
def score(x,txt,lang='hi'):
    seg,_=asr.transcribe(x.astype('f')/(np.max(abs(x))+1e-6),language=lang,beam_size=2,condition_on_previous_text=False,temperature=0,max_new_tokens=150)
    return words(' '.join(a.text for a in seg))
for ds in ['google/fleurs','Trelis/CoSHE-500']:
    try:
        
        totals=np.zeros(10,dtype=int)
        for i,(x,txt) in enumerate(samples(ds,5)):
            t=time.perf_counter()
            z=encode(x)
            y=decode(project(z))
            rtf=(time.perf_counter()-t)*16000/len(x)
            control=decode(z)
            hypothesis=[score(v,txt) for v in [x,control,y,decode(multi(x)),decode(project(predict(x)))]]
            stats=[len(words(txt))]+[Levenshtein.distance(words(txt),a) for a in hypothesis]+[len(hypothesis[0])]+[Levenshtein.distance(hypothesis[0],a) for a in hypothesis[1:4]]
            report(ds,i,round(rtf,3),stats)
            totals+=stats
        report('TOTAL words/source/self/converted/multi/student',ds,totals)
    except Exception:traceback.print_exc()
