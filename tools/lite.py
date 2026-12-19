import torch, json, pathlib, time, numpy as np, soundfile as sf, onnxruntime as ort
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten,tree_unflatten
from src.encoder import Encoder
from src.code_generator import CodeGenerator
from src.utils import AttrDict
from speechbrain.lobes.models.Xvector import Xvector
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from speechbrain.lobes.features import Fbank
from huggingface_hub import hf_hub_download
torch.set_grad_enabled(False)
torch.set_num_threads(2)
torch.manual_seed(42)
h=AttrDict(json.load(open("experiments/base/config.json")))
ck=torch.load("../weights.pt",map_location="cpu",weights_only=True)
enc,gen=Encoder(h),CodeGenerator(h)
for net,key in [(enc,'encoder'),(gen,'generator')]:
    net.load_state_dict(ck[key])
    net.eval()
    net.remove_weight_norm()
chunk=5120
flat,spec=tree_flatten((enc.init_buffers(1,'cpu'),gen.init_buffers(1,'cpu')))
# Width-one convolutions have no historical samples. Keep those tensors out of ONNX.
sizes=[t.numel() for t in flat if t.numel()]
state=torch.cat([t.flatten() for t in flat])
print("STATE",state.shape)
class Lite(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=enc
        self.gen=gen
    def forward(self,v):
        x=v[:chunk].reshape(1,1,chunk)
        sp=v[chunk:chunk+704].view(1,704)
        parts=iter(v[chunk+704:].split(sizes))
        a,b=tree_unflatten([next(parts).reshape(q.shape) if q.numel() else q for q in flat],spec)
        code,a=self.enc(x,a)
        y,b=self.gen(b,is_inference=True,x_hat=code,spkr=sp,pitch=None,energy=None)
        return torch.cat([y.flatten()]+[t.flatten() for t in tree_flatten((a,b))[0] if t.numel()])
out=pathlib.Path('../Models')
out.mkdir(exist_ok=True)
def export(net,x,name):
    net.eval()
    print("Starting",name)
    gold=net(x)
    print("Native",name,gold.shape)
    path=str(out/(name+'.onnx'))
    torch.onnx.export(net,x,path,opset_version=17,input_names=['input'],output_names=['output'])
    print("Exported",name)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    s=ort.InferenceSession(path,opts,providers=['CPUExecutionProvider'])
    pred=torch.from_numpy(s.run(None,{'input':x.numpy()})[0])
    err=float((gold-pred).norm()/gold.norm())
    print("PASS",name,pred.shape,err)
    assert torch.isfinite(pred).all() and err<0.01
    return s
def sample(name):
    x,sr=sf.read('../'+name+'.wav',dtype='float32')
    assert sr==16000
    return torch.from_numpy(x[:80000]).contiguous()
x=sample("source")
ref=sample("target")
lite=Lite().eval()
probe=torch.cat([x[:chunk],torch.randn(704),state])
original=lite(probe.clone())
from src.causal_resblock import ResBlock,LRELU_SLOPE
def functional(self,x,ctx):
    a,b=ctx
    one,two=[],[]
    for i,(c,d) in enumerate(zip(self.convs1,self.convs2)):
        j,k=self.buf_indices[i],self.buf_lengths[i]
        u=torch.cat([a[...,j:j+k],x],-1)
        one.append(u[...,-k:])
        v=c(F.leaky_relu(u,LRELU_SLOPE))
        j,k=self.buf_indices_conv2[i],self.buf_lengths_conv2[i]
        u=torch.cat([b[...,j:j+k],v],-1)
        two.append(u[...,-k:])
        x=d(F.leaky_relu(u,LRELU_SLOPE))+x
    return x,(torch.cat(one,-1),torch.cat(two,-1))
ResBlock.forward=functional
torch.testing.assert_close(lite(probe),original)
session=export(lite,probe,"Lite")
class Profile(nn.Module):
    def __init__(self):
        super().__init__()
        self.fb1=Fbank(n_mels=24)
        self.fb2=Fbank(n_mels=80)
        self.xv=Xvector(in_channels=24,activation=nn.LeakyReLU,tdnn_blocks=5,tdnn_channels=[512]*4+[1500],tdnn_kernel_sizes=[5,3,3,1,1],tdnn_dilations=[1,2,3,1,1],lin_neurons=512)
        self.ec=ECAPA_TDNN(input_size=80,channels=[1024]*4+[3072],kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192)
        for key,net in [('xvect',self.xv),('ecapa',self.ec)]:
            path=hf_hub_download('speechbrain/spkrec-'+key+'-voxceleb','embedding_model.ckpt')
            print("MODEL",key,path)
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        basis=torch.fft.rfft(torch.eye(400)).T
        self.register_buffer('filters',(torch.cat([basis.real,basis.imag])*self.fb1.compute_STFT.window)[:,None])
    def embed(self,a,b):
        return torch.cat([net(f-f.mean(1,keepdim=True)).flatten() for net,f in [(self.xv,a),(self.ec,b)]])
    def forward(self,x):
        z=F.conv1d(F.pad(x.view(1,1,-1),(200,200),mode='reflect'),self.filters,stride=160)
        power=(z[:,:201].square()+z[:,201:].square()).transpose(1,2)
        return self.embed(self.fb1.compute_fbanks(power),self.fb2.compute_fbanks(power))
profile=Profile().eval()
gold=profile.embed(profile.fb1(ref[None]),profile.fb2(ref[None]))
sim=F.cosine_similarity(gold,profile(ref),dim=0)
print("PASS profile cosine",sim)
assert sim>0.99
ps=export(profile,ref,'Speaker')
sp=torch.from_numpy(ps.run(None,{'input':ref.numpy()})[0])
assert sp.numel()==704
v=state
ys=[]
times=[]
for part in F.pad(x,(0,(-x.numel())%chunk+chunk)).split(chunk):
    inp=torch.cat([part,sp,v])
    start=time.monotonic()
    y=torch.from_numpy(session.run(None,{'input':inp.numpy()})[0])
    times.append(time.monotonic()-start)
    assert y.numel()==chunk+state.numel()
    target=lite(inp)
    assert (target[:chunk]-y[:chunk]).norm()/target[:chunk].norm().clamp_min(.001)<.04
    ys.append(y[:chunk])
    v=y[chunk:]
def envelope(t):
    return t[:(len(t)//80)*80].reshape(-1,80).square().mean(1).sqrt().numpy()
def lag(x,y):
    a=envelope(x)
    b=envelope(y)
    vals=[np.corrcoef(a,b[i:i+len(a)])[0,1] for i in range(min(100,len(b)-len(a)+1))]
    print("TIMING lag samples",np.argmax(vals)*80,max(vals))
    return int(np.argmax(vals))*80
offset=lag(x,torch.cat(ys))
audio=torch.cat(ys)[offset:offset+len(x)]
(out/'delay.txt').write_text(str(offset))
assert torch.isfinite(audio).all() and audio.std()>0.0001
print("TIMING 320ms chunk ms",1000*np.percentile(times,[50,95,100]),"std",audio.std())
(out/'state.txt').write_text(str(state.numel()))
sp.numpy().tofile(out/'TestVoice.bin')
sf.write('../converted.wav',audio.numpy(),16000)

for name in ["second","third","hindi"]:
    src=sample(name)
    parts=[]
    buf=state
    for part in F.pad(src,(0,(-src.numel())%chunk+chunk)).split(chunk):
        inp=torch.cat([part,sp,buf])
        y=torch.from_numpy(session.run(None,{'input':inp.numpy()})[0])
        parts.append(y[:chunk])
        buf=y[chunk:]
    wav=torch.cat(parts)
    lag(src,wav)
    sf.write('../'+name+'-full.wav',wav[offset:offset+len(src)].numpy(),16000)

orig=pathlib.Path('../Original')
old=ort.InferenceSession(str(orig/'Lite.onnx'),providers=['CPUExecutionProvider'])
for name in ["source","second","third","hindi"]:
    parts=[]
    buf=torch.zeros(int((orig/'state.txt').read_text()))
    src=sample(name)
    for part in F.pad(src,(0,(-src.numel())%2560+5120)).split(2560):
        y=torch.from_numpy(old.run(None,{'input':torch.cat([part,sp,buf]).numpy()})[0])
        parts.append(y[:2560])
        buf=y[2560:]
    wav=torch.cat(parts)
    lag(src,wav)
    sf.write('../'+name+'-lite.wav',wav[:len(src)].numpy(),16000)
