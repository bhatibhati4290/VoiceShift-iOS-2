"""Fixed five-second Seed-VC Tiny graphs, CPU float32. Run in pinned seed-vc tree."""
import os, types, inspect, pathlib, time, gc
import numpy as np
import torch, torchaudio, librosa, soundfile as sf
import torch.nn.functional as F
import onnxruntime as ort
import inference as vc
from torch import nn
from torchaudio.compliance.kaldi import get_mel_banks

torch.manual_seed(32)
torch.set_grad_enabled(False)
torch.set_num_threads(2)
args=types.SimpleNamespace(checkpoint="DiT_uvit_tat_xlsr_ema.pth",config="config_dit_mel_seed_uvit_xlsr_tiny.yml",fp16=False,f0_condition=False)
model,semantic,_,voc,camp,mel,params=vc.load_models(args)
print("Loaded",params, type(voc))
dest=pathlib.Path("../Models")
dest.mkdir(exist_ok=True)
def export(name,module,x):
    module.eval()
    path=str(dest/(name+".onnx"))
    print("Exporting",name,flush=True)
    gold=module(x).detach().numpy()
    torch.onnx.export(module,(x,),path,opset_version=17,input_names=["input"],output_names=["output"],dynamo=False)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    sess=ort.InferenceSession(path,opts,providers=["CPUExecutionProvider"])
    start=time.monotonic()
    out=sess.run(None,{"input":x.numpy()})[0]
    err=np.linalg.norm(out-gold)/max(np.linalg.norm(gold),1e-7)
    print("GRAPH",name,x.shape,out.shape,os.path.getsize(path),time.monotonic()-start,"relative",err,flush=True)
    assert out.ndim==1 and np.isfinite(out).all()
    if name=="Decode":
        spec=lambda y: torch.stft(torch.from_numpy(y),1024,256,window=torch.hann_window(1024),return_complex=True).abs()
        spectral=(spec(out)-spec(gold)).norm()/spec(gold).norm()
        print("Spectral relative",float(spectral))
        assert err<0.08 and spectral<0.04
    else: assert err<0.025, err
    return torch.from_numpy(out)
def clip(folder):
    files=sorted(pathlib.Path("examples",folder).rglob("*.wav"))
    if not files: files=sorted(pathlib.Path("examples").rglob("*.wav"))
    for p in files:
        x,_=librosa.load(p,sr=22050,duration=5.1)
        if len(x)>22050*3:
            print("public fixture",p)
            return torch.from_numpy(np.pad(x[:110250],(0,max(0,110250-len(x)))))
    raise RuntimeError("Missing public fixture")
src=clip("source")
ref=clip("reference")
resample=torchaudio.transforms.Resample(22050,16000)
M=mel(ref[None])
C,T=M.shape[1:]
print("mel size",C,T)
def dft(n,w):
    b=torch.fft.rfft(torch.eye(n)).T
    return (torch.cat([b.real,b.imag])*w).unsqueeze(1)
class Profile(nn.Module):
    def __init__(self):
        super().__init__()
        self.camp=camp
        self.rs=resample
        n=params["n_fft"]
        self.register_buffer("spec",dft(n,torch.hann_window(n)))
        self.register_buffer("bank",torch.from_numpy(librosa.filters.mel(sr=22050,n_fft=n,n_mels=C,fmin=params["fmin"],fmax=params["fmax"])))
        self.register_buffer("frames",torch.arange(498)[:,None]*160+torch.arange(400))
        self.register_buffer("window",torch.hann_window(400,periodic=False)**0.85)
        self.register_buffer("kaldi",dft(512,torch.ones(512))[:,0,:400].T.contiguous())
        self.register_buffer("kb",F.pad(get_mel_banks(80,512,16000,20,0,100,-500,1)[0],(0,1)).T.contiguous())
    def forward(self,x):
        pad=(params["n_fft"]-params["hop_size"])//2
        r,i=F.conv1d(F.pad(x[None,None],(pad,pad),mode="reflect"),self.spec,stride=params["hop_size"]).chunk(2,1)
        m=torch.log(torch.clamp(self.bank@torch.sqrt(r[0]**2+i[0]**2+1e-9),min=1e-5))
        z=self.rs(x[None])[0][self.frames]
        z=z-z.mean(-1,keepdim=True)
        z=(z-0.97*torch.cat([z[:,:1],z[:,:-1]],1))*self.window
        a,b=(z@self.kaldi).chunk(2,-1)
        f=torch.log(torch.clamp((a*a+b*b)@self.kb,min=1.1920929e-7))
        style=self.camp((f-f.mean(0,keepdim=True))[None])
        return torch.cat([m.flatten(),style.flatten()])
class Content(nn.Module):
    def __init__(self):
        super().__init__()
        self.rs=resample
        self.net=inspect.getclosurevars(semantic).nonlocals["wav2vec_model"]
        self.lr=model.length_regulator
    def forward(self,x):
        y=self.rs(x[None])
        y=y-y.mean(-1,keepdim=True)
        y=y/torch.sqrt((y*y).mean(-1,keepdim=True)+1e-7)
        h=self.net(y,return_dict=False)[0]
        return self.lr(h,ylens=torch.LongTensor([T]),n_quantizers=3,f0=None)[0].flatten()
enc=Content().eval()
cond=export("Content",enc,src)
reference=enc(ref)
official=model.length_regulator(semantic(resample(src[None])),ylens=torch.LongTensor([T]),n_quantizers=3,f0=None)[0].flatten()
print("Content vs original",float((cond-official).norm()/official.norm()))
assert (cond-official).norm()/official.norm()<0.04
profile=export("Profile",Profile(),ref)
feat=torchaudio.compliance.kaldi.fbank(resample(ref[None]),num_mel_bins=80,dither=0,sample_frequency=16000)
style=camp((feat-feat.mean(0,keepdim=True))[None])
print("Profile similarity",F.cosine_similarity(style,profile[C*T:][None]),"mel error",float((profile[:C*T]-M.flatten()).abs().mean()))
assert F.cosine_similarity(style,profile[C*T:][None]).item()>0.98
D=cond.numel()
P=profile.numel()
class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=model.cfm.estimator
    def forward(self,v):
        c,r,p,x,t,dt=v.split([D,D,P,C*T,1,1])
        c=c.reshape(1,T,-1)
        r=r.reshape(1,T,-1)
        if model.cfm.zero_prompt_speech_token: r=torch.zeros_like(r)
        mu=torch.cat([r,c],1)
        m=p[:C*T].reshape(1,C,T)
        s=p[C*T:].reshape(1,-1)
        z=x.reshape(1,C,T)
        y=torch.cat([torch.zeros_like(z),z],2)
        if getattr(self,"fast",False):
            frames=3*T if isinstance(self,LongPrompt) else 2*T
            pred=self.net(y,torch.cat([m,torch.zeros_like(z)],2),torch.LongTensor([frames]),t,s,mu)
            return (z+dt*pred[:,:,-T:]).flatten()
        def pair(a): return torch.cat([a,torch.zeros_like(a)],0)
        pos,neg=self.net(y.repeat(2,1,1),pair(torch.cat([m,torch.zeros_like(m)],2)),torch.LongTensor([2*T]),t.repeat(2),pair(s),pair(mu)).chunk(2,0)
        return (z+dt*(1.7*pos[:,:,T:]-0.7*neg[:,:,T:])).flatten()
noise=torch.randn(C*T)
noise.numpy().tofile(dest/"noise.bin")
step=Step().eval()
fixed=torch.cat([cond,reference,profile])
export("Step",step,torch.cat([fixed,noise,torch.tensor([0.,0.1])]))
x=noise
for j in range(10): x=step(torch.cat([fixed,x,torch.tensor([j/10,0.1])]))

n=voc.istft_params["n_fft"]
hop=voc.istft_params["hop_len"]
w=voc.stft_window
voc.register_buffer("fourier",dft(n,w))
eye=torch.eye(n//2+1)
inv=torch.fft.irfft(torch.cat([eye,1j*eye],0),n=n)
voc.register_buffer("inverse",(inv*w).unsqueeze(1))
def stft(self,y):
    return F.conv1d(F.pad(y[:,None],(n//2,n//2),mode="reflect"),self.fourier,stride=hop).chunk(2,1)
def istft(self,magnitude,phase):
    a=magnitude.clamp(max=100)
    frames=torch.cat([a*phase.cos(),a*phase.sin()],1)
    total=F.conv_transpose1d(frames,self.inverse,stride=hop)
    den=F.conv_transpose1d(torch.ones_like(frames[:,:1]),self.stft_window.square()[None,None],stride=hop)
    return (total/den.clamp(min=1e-7))[:,0,n//2:-n//2]
sine=voc.m_source.l_sin_gen
harm=sine.harmonic_num+1
sine.register_buffer("multiples",torch.arange(1,harm+1).float()[None,:,None])
phase=torch.rand(1,harm,1)*2*np.pi-np.pi
phase[:,0]=0
sine.register_buffer("phase",phase)
sine.register_buffer("fixed",torch.randn(1,harm,T*256))
def generate(self,f0):
    freq=f0*self.multiples/self.sampling_rate
    theta=torch.cumsum(freq.double(),-1).float()
    theta=(theta-torch.floor(theta))*2*np.pi
    uv=(f0>self.voiced_threshold).float()
    noise=(uv*self.noise_std+(1-uv)*self.sine_amp/3)*self.fixed
    return self.sine_amp*torch.sin(theta+self.phase)*uv+noise,uv,noise
sine.forward=types.MethodType(generate,sine)
original=voc(x.reshape(1,C,T))
voc._stft=types.MethodType(stft,voc)
voc._istft=types.MethodType(istft,voc)
class Decode(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=voc
    def forward(self,x): return self.net(x.reshape(1,C,T)).flatten()
dec=Decode().eval()
print("DFT relative error",float((dec(x)-original.flatten()).norm()/original.norm()))
assert (dec(x)-original.flatten()).norm()/original.norm()<0.01
audio=export("Decode",dec,x)
assert 0.0001<audio.std()<0.7
def session(name):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(dest/(name+".onnx")),opts,providers=["CPUExecutionProvider"])
content=session("Content")
source=content.run(None,{"input":src.numpy()})[0]
prompt=content.run(None,{"input":ref.numpy()})[0]
del content
prof=session("Profile").run(None,{"input":ref.numpy()})[0]
ortstep=session("Step")
state=noise.numpy()
for index in range(10):
    value=np.concatenate([source,prompt,prof,state,np.array([index/10,.1],np.float32)])
    state=ortstep.run(None,{"input":value})[0]
signal=session("Decode").run(None,{"input":state})[0]
print("End to end",signal.shape,"std",signal.std(),"mel error",np.linalg.norm(x.numpy()-state)/np.linalg.norm(x.numpy()))
assert np.isfinite(signal).all() and 0.0001<signal.std()<0.7
assert np.linalg.norm(x.numpy()-state)/np.linalg.norm(x.numpy())<0.05
# Use synthetic test inputs for native smoke test, never bundle public source recordings.
print("PASS exports",T,C,D,P)

# Independent five-second reference blocks retain their aligned mel and content.
class LongPrompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=model.cfm.estimator
    def forward(self,v):
        c,r1,r2,p1,p2,x,t,dt=v.split([D,D,D,P,P,C*T,1,1])
        r=torch.cat([r1,r2]).reshape(1,2*T,-1)
        if model.cfm.zero_prompt_speech_token: r=torch.zeros_like(r)
        mu=torch.cat([r,c.reshape(1,T,-1)],1)
        m=torch.cat([p1[:C*T].reshape(1,C,T),p2[:C*T].reshape(1,C,T)],2)
        s=((p1[C*T:]+p2[C*T:])*0.5).reshape(1,-1)
        z=x.reshape(1,C,T)
        y=torch.cat([torch.zeros_like(m),z],2)
        if getattr(self,"fast",False):
            frames=3*T if isinstance(self,LongPrompt) else 2*T
            pred=self.net(y,torch.cat([m,torch.zeros_like(z)],2),torch.LongTensor([frames]),t,s,mu)
            return (z+dt*pred[:,:,-T:]).flatten()
        def pair(a): return torch.cat([a,torch.zeros_like(a)],0)
        pos,neg=self.net(y.repeat(2,1,1),pair(torch.cat([m,torch.zeros_like(z)],2)),torch.LongTensor([3*T]),t.repeat(2),pair(s),pair(mu)).chunk(2,0)
        return (z+dt*(1.7*pos[:,:,2*T:]-0.7*neg[:,:,2*T:])).flatten()
long=LongPrompt().eval()
fixed10=torch.cat([cond,reference,reference,profile,profile])
export("Step10",long,torch.cat([fixed10,noise,torch.tensor([0.,0.2])]))

for net,data,name in [(step,fixed,"Fast"),(long,fixed10,"Fast10")]:
    inputs=torch.cat([data,noise,torch.tensor([0.,1/3])])
    baseline=net(inputs)
    net.fast=True
    candidate=export(name,net,inputs)
    assert not torch.allclose(baseline,candidate)
    state=noise
    for i in range(3):
        state=net(torch.cat([data,state,torch.tensor([i/3,1/3])]))
    wav=dec(state)
    assert torch.isfinite(wav).all() and wav.std()>1e-5
    print("PASS single branch",name,wav.shape)
