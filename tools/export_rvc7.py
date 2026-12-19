import numpy as np, torch, torchaudio, faiss, types, pathlib, time, gc, math
from torch import nn
from torch.nn import functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import HubertModel
import onnxruntime as ort
from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid
torch.manual_seed(123)
torch.set_grad_enabled(False)
torch.set_num_threads(2)
import sys
local=len(sys.argv)>1
repo="Nekochu/RVC-VCTK_Voice-sample"
info=None if local else HfApi().model_info(repo,revision="005c2f948ee9dafd7e3aa7f261b4c3a24beebeef")
files=[] if local else [x.rfilename for x in info.siblings]
if not local: print("VCTK",info.sha,[x for x in files if x.endswith((".pth",".index"))])
def fetch(path): return hf_hub_download(repo,path,revision=info.sha)
def export(net,x,name):
    net.eval()
    path="Models/"+name+".onnx"
    gold=net(x).numpy()
    assert np.isfinite(gold).all() and gold.std()>1e-5
    torch.onnx.export(net,(x,),path,opset_version=17,input_names=["input"],output_names=["output"],dynamo=False)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    session=ort.InferenceSession(path,opts,providers=["CPUExecutionProvider"])
    start=time.monotonic()
    out=session.run(None,{"input":x.numpy()})[0]
    err=np.linalg.norm(out-gold)/np.linalg.norm(gold)
    print("PASS graph",name,out.shape,"seconds",time.monotonic()-start,"relative",err)
    assert err<0.05 and np.isfinite(out).all()
    return torch.from_numpy(out)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rs=torchaudio.transforms.Resample(22050,16000)
        import argparse
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
        path=hf_hub_download("lj1995/VoiceConversionWebUI","hubert_base.pt",revision="e6d0c1a17da07c33557852f9dfa2bd44cc75737d")
        # Ignore training vocabulary metadata without importing fairseq or running its code.
        dictionary=type("Dictionary",(),{"__module__":"fairseq.data.dictionary"})
        with torch.serialization.safe_globals([argparse.Namespace,dictionary]):
            ck=torch.load(path,map_location="cpu",weights_only=True)
        state={k:v for k,v in ck["model"].items() if k.startswith(("feature_extractor.","layer_norm.","post_extract_proj.","encoder.layers.","encoder.layer_norm.","encoder.pos_conv."))}
        self.net=torchaudio.models.hubert_base()
        self.net.load_state_dict(_convert_state_dict(state),strict=True)
        print("Loaded RVC ContentVec",path)
    def forward(self,x):
        s=self.rs(x[None])
        f=self.net.extract_features(F.pad(s,(80,80),mode="reflect"),num_layers=12)[0][-1]
        return f.flatten()
def sine(self,f0,upp):
    freq=F.interpolate(f0[:,None],scale_factor=float(upp),mode="nearest").transpose(1,2)
    phase=torch.cumsum((freq/self.sampling_rate).double(),dim=1).float()
    uv=(freq>0).float()
    noise=(uv*self.noise_std+(1-uv)*self.sine_amp/3)*self.fixed
    return self.sine_amp*torch.sin(phase*(2*math.pi))*uv+noise,uv,noise
class Synth(nn.Module):
    def __init__(self,path,centers):
        super().__init__()
        ck=torch.load(path,map_location="cpu",weights_only=True)
        print("config",ck["config"],ck.get("version"))
        assert ck["weight"]["enc_p.emb_phone.weight"].shape[1]==768
        config=list(ck["config"])
        config[-3]=ck["weight"]["emb_g.weight"].shape[0]
        self.net=SynthesizerTrnMs768NSFsid(*config,is_half=False)
        del self.net.enc_q
        miss=self.net.load_state_dict(ck["weight"],strict=False)
        assert not miss.missing_keys,miss.missing_keys
        self.net.eval()
        self.net.dec.remove_weight_norm()
        self.net.flow.remove_weight_norm()
        self.register_buffer("bank",centers)
        self.register_buffer("random",torch.randn(1,config[2],100)*0.55)
        s=self.net.dec.m_source.l_sin_gen
        s.register_buffer("fixed",torch.randn(1,100*self.net.dec.upp,1))
        s.forward=types.MethodType(sine,s)
        self.down=torchaudio.transforms.Resample(self.net.dec.upp*100,22050)
    def forward(self,x):
        phone=x[:38400].reshape(50,768)
        f0=x[38400:38500].reshape(1,100)
        dist=(phone**2).sum(1,keepdim=True)+(self.bank**2).sum(1)[None]-2*(phone@self.bank.T)
        d,idx=torch.topk(dist,8,dim=1,largest=False)
        w=d.clamp(min=1e-4).pow(-2)
        found=((w/w.sum(1,keepdim=True))[:,:,None]*self.bank[idx]).sum(1)
        mix=x[-1]*torch.where(f0[:,::2].T>0,1.,0.25)
        feat=(phone+mix*(found-phone)).repeat_interleave(2,0)[None]
        mel=1127*torch.log1p(f0/700)
        lo,hi=[1127*math.log1p(a/700) for a in (50,1100)]
        pitch=torch.round(((mel-lo)*254/(hi-lo)+1).clamp(1,255)).long()
        g=self.net.emb_g.weight[0].reshape(1,-1,1)
        m,logs,mask=self.net.enc_p(feat,pitch,torch.LongTensor([100]))
        z=self.net.flow((m+logs.exp()*self.random)*mask,mask,g=g,reverse=True)
        return self.down(self.net.dec(z*mask,f0,g=g)[0]).flatten()
t=torch.arange(22050)/22050
demo=0.17*torch.sin(2*math.pi*142*t+torch.sin(t*9)*4)
pathlib.Path("Models").mkdir(exist_ok=True)
if local:
    if len(sys.argv)!=4: raise SystemExit('Expected trained weights, matching index and output path')
    weights,index_path,output=sys.argv[1:]
    ck=torch.load(weights,map_location="cpu",weights_only=True)
    if ck.get("version")!="v2" or int(ck.get("f0",0))!=1 or int(ck["config"][-1])!=40000: raise ValueError("Select RVC v2, 40k, with pitch conditioning")
    index=faiss.read_index(index_path)
    if index.d!=768 or not 8<=index.nlist<=16384: raise ValueError("Expected a 768-wide IVF index from the same training run")
    centers=index.quantizer.reconstruct_n(0,index.nlist)
    assert np.isfinite(centers).all()
    voice=Synth(weights,torch.tensor(centers))
    pitch=145+torch.sin(torch.arange(100)/13)*18
    inp=torch.cat([torch.randn(38400)*0.1,pitch,torch.tensor([0.45])])
    y=export(voice,inp,"Trained")
    assert y.numel()==22050
    import shutil
    shutil.copyfile("Models/Trained.onnx",output)
    print("PASS private decoder",output)
    sys.exit()
features=export(Encoder(),demo,"Content")
assert features.numel()==38400
gc.collect()
voices=[]
for sex in ["M","F"]:
    count=0
    for folder in (["M/p226"] if sex=="M" else ["F/p231"]):
        paths=[f for f in files if f.startswith(folder+"/")]
        weights=[f for f in paths if f.endswith(".pth")]
        indexes=[f for f in paths if f.endswith(".index") and "added" in f and "v2" in f]
        if not indexes: continue
        name="MBlend" if "ALL_M" in folder else sex+folder.split("/")[1]
        print("Testing",name,weights,indexes)
        index=faiss.read_index(fetch(indexes[0]))
        assert index.d==768
        centroids=index.quantizer.reconstruct_n(0,index.nlist)
        assert np.isfinite(centroids).all()
        voice=Synth(fetch(weights[0]),torch.tensor(centroids))
        pitch=145+torch.sin(torch.arange(100)/13)*18
        inp=torch.cat([features,pitch,torch.tensor([0.5])])
        y=export(voice,inp,name)
        assert y.numel()==22050 and not torch.allclose(y,demo)
        voices.append(name)
        if sex=="M":
            import subprocess
            subprocess.run([sys.executable,__file__,fetch(weights[0]),fetch(indexes[0]),"Models/ImportTest.onnx"],check=True)
        del voice,index
        gc.collect()
        count+=1
        if count==1: break
    assert count==1
print("VOICES",voices)
pathlib.Path("Models/Voices.txt").write_text("\n".join(voices))
pathlib.Path("Models/Notices.txt").write_text("Voice models adapted from https://huggingface.co/"+repo+" revision "+info.sha+" (Apache 2.0). VCTK corpus, University of Edinburgh. Converted to ONNX with compressed retrieval centroids and deterministic excitation. ContentVec 500 from lj1995/VoiceConversionWebUI hubert_base.pt (MIT). RVC Project, MIT license.")
