import torch, torchaudio, time, numpy as np, soundfile as sf
from sparc import load_model
from huggingface_hub import hf_hub_download,model_info
repo="cheoljun95/Speech-Articulatory-Coding"
print(model_info(repo).card_data)
print(open(hf_hub_download(repo,'model_multiling.yaml')).read()[:1800])
torch.set_num_threads(3)
coder=load_model('multi',device='cpu')
def sample(name):
    w,s=torchaudio.load(torchaudio.utils.download_asset('tutorial-assets/'+name))
    return torchaudio.functional.resample(w[0],s,16000).numpy()
x=sample('Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav')
y,s=sf.read(__import__('librosa').ex('libri2'))
y=__import__('librosa').resample(y,orig_sr=s,target_sr=16000)[:160000].astype('float32')
start=time.perf_counter()
z=coder.convert(x,y)
print('TIMING',time.perf_counter()-start,len(x),len(z),np.std(z))
assert np.isfinite(z).all() and np.std(z)>0.001
import onnxruntime as ort, os, torchcrepe
from torch import nn
from torch.nn import functional as F
os.makedirs('Models',exist_ok=True)
os.chdir('Models')
inv=coder.inverter
class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=inv.speech_model
        from scipy.signal import butter,filtfilt
        self.register_buffer("smooth",torch.tensor(filtfilt(*butter(5,10,fs=50),np.eye(249),axis=0).copy(),dtype=torch.float))
        self.linear=inv.linear_model
        self.speaker=coder.speaker_encoder.spk_enc
        self.intensity=coder.source_extractor.intensity_model
    def forward(self,x):
        a=x[:80000].view(1,-1)
        a=(a-a.mean())/a.std(unbiased=False).clamp_min(1e-6)
        b=F.pad(a,(160,160)) if inv.zero_pad else a
        h=self.net(b,output_hidden_states=True).hidden_states
        e=self.linear(self.smooth@h[inv.tgt_layer])
        w=x[80000:80000+e.size(1)].view(1,-1,1)
        s=self.speaker((h[inv.spk_target_layer]*w).sum(1)/w.sum().clamp_min(1e-6))
        return torch.cat([s.flatten(),self.intensity(a).flatten()[:e.size(1)],e.flatten()])
class Synth(nn.Module):
    def __init__(self):
        super().__init__()
        self.gen=coder.generator
    def forward(self,x):
        return self.gen(x[64:].reshape(1,-1,14).transpose(1,2),x[:64].view(1,64)).flatten()
class Pitch(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=torchcrepe.infer.model
    def forward(self,x):
        return self.model(x.view(-1,1024)).flatten()
def export(name,m,v,dynamic=False):
    m.eval()
    file=name+'.onnx'
    with torch.no_grad():
        out=m(v).numpy()
        torch.onnx.export(m,v,file,input_names=['input'],output_names=['output'],opset_version=17,dynamic_axes={'input':{0:'samples'},'output':{0:'length'}} if dynamic else None)
    sess=ort.InferenceSession(file,providers=['CPUExecutionProvider'])
    res=sess.run(None,{'input':v.numpy()})[0]
    err=np.linalg.norm(out-res)/np.linalg.norm(out)
    print('CHECK',name,len(res),err,os.stat(file).st_size)
    assert err<.01
    return res
x=np.resize(x,80000)
y=y[:80000]
a=coder.encode(x)
b=coder.encode(y)
z=coder.convert(src_code=a,trg_code=b)
own=coder.convert(src_code=a,trg_code=a)
print('REFERENCE',np.std(z-own),a['pitch_stats'],b['pitch_stats'],len(z),a['ema'].shape)
assert np.std(z-own)>0.002
for name,vec in [('source',x),('reference',y),('converted',np.pad(z,(0,80000-len(z))))]:
    sf.write(name+'.wav',vec,16000,subtype='FLOAT')
export('Pitch',Pitch(),torch.randn(25*1024))
p=coder._shift_pitch(a['pitch'],a['pitch_stats'],b['pitch_stats'])
art=coder._match_and_cat([a['ema'],p,a['loudness']])
export('Synth',Synth(),torch.Tensor(np.r_[b['spk_emb'],art.flatten()]),True)
w=np.resize(a['periodicity'],250)
export('Features',Features(),torch.Tensor(np.r_[x,w]))
