import json, sys, pathlib
import numpy as np
import torch
import torch.nn.functional as F
import coremltools as ct
import soundfile as sf
from scipy.signal import resample_poly
from openvoice.models import SynthesizerTrn
from openvoice import commons

torch.set_num_threads(2)
torch.manual_seed(12)
cfg = json.load(open("converter/config.json"))
assert cfg["data"]["sampling_rate"] == 22050 and cfg["model"]["zero_g"]
net = SynthesizerTrn(0,513,n_speakers=0,**cfg["model"]).eval()
def weights(path):
    return torch.load(path,map_location="cpu",weights_only=True)
missing, extra = net.load_state_dict(weights("converter/checkpoint.pth")["model"], strict=False)
assert not missing, missing
for layer in net.modules():
    if hasattr(layer,"weight_g"):
        torch.nn.utils.remove_weight_norm(layer)
for param in net.parameters():
    param.requires_grad_(False)
n = 431*256
class Convert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = net
        basis = torch.fft.rfft(torch.eye(1024),dim=1).T
        self.register_buffer("kernel", (torch.cat([basis.real,basis.imag])*torch.hann_window(1024)).unsqueeze(1))
        self.register_buffer("noise",torch.randn(1,192,431)*0.3)
    def profile(self,audio):
        x = F.pad(audio,(384,384),mode="reflect")
        re, im = F.conv1d(x,self.kernel,stride=256).chunk(2,1)
        spec = torch.sqrt(re*re+im*im+1e-6)
        return spec, self.model.ref_enc(spec.transpose(1,2).contiguous()).unsqueeze(-1)
    def forward(self,audio,style,strength,variation):
        spec, src = self.profile(audio)
        tgt = style
        tgt = tgt + (1.0-strength)*(src-tgt)
        mask = torch.ones((1,1,431))
        enc = self.model.enc_q
        zero = torch.zeros_like(src)
        m, logs = enc.proj(enc.enc(enc.pre(spec),mask,g=zero)).chunk(2,1)
        z = m + variation*self.noise*torch.exp(logs)
        latent = self.model.flow(z,mask,g=src)
        out = self.model.flow(latent,mask,g=tgt,reverse=True)
        return self.model.dec(out,g=zero)

def gate(x,y,channels):
    a,b = (x+y).chunk(2,1)
    return torch.tanh(a)*torch.sigmoid(b)
model = Convert().eval()
samples,sr=sf.read(sorted(pathlib.Path("test_wavs").rglob("*.wav"))[0],always_2d=True)
samples=resample_poly(samples.mean(1),22050,sr)[:110250]
audio=torch.tensor(np.pad(samples,(0,n-len(samples))),dtype=torch.float32).reshape(1,1,n)
audio.numpy().reshape(-1)[:110250].astype("<f4").tofile("Demo.f32")
presets = {"India":"en-india","US":"en-us","Nova":"en-newest","Rowan":"en-br","Atlas":"en-au","Hana":"jp"}
synthetic={}
with torch.no_grad():
    for name in ("Bass","Velvet","Amber","Noir","Miles","Theo","Evan","Kai","Iris","Lena","Maya","Elle"):
        x,sr=sf.read("../stock/"+name+".wav")
        x=resample_poly(x,22050,round(sr*(0.90 if name=="Bass" else (0.94 if name=="Noir" else 1.0))))
        parts=[]
        for start in range(0,len(x)-110249,110250):
            y=x[start:start+110250]
            if name in ("Miles","Theo","Evan","Kai","Iris","Lena","Maya","Elle"):
                energy=np.sqrt(np.mean(y.reshape(-1,441)**2,axis=1))
                y=y*min(8,0.055/max(np.percentile(energy,90),1e-5),0.85/max(np.max(np.abs(y)),1e-5))
            else:
                y=y*0.75/np.max(np.abs(y))
            y=np.pad(y,(0,n-len(y)))
            parts.append(model.profile(torch.tensor(y,dtype=torch.float32).reshape(1,1,n))[1])
        assert len(parts)>=2
        if name in ("Evan","Kai","Maya","Elle"):
            assert len(parts)==6
            synthetic[name]=0.75*torch.stack(parts[:3]).mean(0)+0.25*torch.stack(parts[3:]).mean(0)
        else:
            synthetic[name]=torch.stack(parts).mean(0)
        presets[name]=name
def voice(key):
    if key in synthetic: return synthetic[key]
    return weights("base_speakers/ses/"+key+".pth").reshape(1,256,1).float()
style=voice("en-india")
full=torch.ones(1,1,1)
variants = [(name+suffix,key,suffix) for suffix in ("","Soft","Gentle") for name,key in presets.items()]
with torch.no_grad():
    ref=model(audio,style,full,full.clone())
    assert ref.shape==audio.shape and torch.isfinite(ref).all() and ref.std()>1e-5
    commons.fused_add_tanh_sigmoid_multiply=gate
    torch.testing.assert_close(model(audio,style,full,full.clone()),ref)
    traced=torch.jit.trace(model,(audio,style,full,full.clone()),check_trace=False)
    skip=sys.platform!="darwin"
    ml=ct.convert(traced,inputs=[ct.TensorType(name="audio",shape=audio.shape),ct.TensorType(name="style",shape=style.shape),ct.TensorType(name="strength",shape=full.shape),ct.TensorType(name="variation",shape=full.shape)],
                  outputs=[ct.TensorType(name="converted")],minimum_deployment_target=ct.target.iOS18,
                  compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=True)
    for i,(name,key,suffix) in enumerate(variants):
        selector=voice(key)
        if not suffix: selector.numpy().astype("<f4").tofile(name+".voice")
        female=key in ("Velvet","Amber","Noir","Iris","Lena","Maya","Elle")
        levels=[0.55,0.65,0.72] if key=="Bass" else ([0.60,0.72,0.85] if female else [0.65,0.80,1.0])
        if key in ("Miles","Theo","Evan","Kai","Iris","Lena","Maya","Elle"): levels=[0.60,0.72,0.85]
        strength=full*levels[["Gentle","Soft",""].index(suffix)]
        variation=full*(0.7 if female else 1.0)
        expected=model(audio,selector,strength,variation).numpy()
        if suffix:
            original=np.load(name.removesuffix(suffix)+".npz")["expected"]
            assert not np.allclose(expected,original)
        assert np.isfinite(expected).all() and np.std(expected)>1e-5 and not np.allclose(expected,audio.numpy())
        if i: assert not np.allclose(expected,ref.numpy())
        np.savez(name+".npz",audio=audio.numpy(),style=selector.numpy(),strength=strength.numpy(),variation=variation.numpy(),expected=expected)
        expected.reshape(-1)[:110250].astype("<f4").tofile(name+".f32")
        sf.write(name+".wav",expected.reshape(-1)[:110250],22050)
    ml.save("Tone.mlpackage")

    # Export the same reference encoder for local user-supplied audio.
    class Profile(torch.nn.Module):
        def __init__(self,base):
            super().__init__()
            self.base=base
        def forward(self,audio):
            return self.base.profile(audio)[1]
    encoder=Profile(model).eval()
    traced_profile=torch.jit.trace(encoder,(audio,),check_trace=False)
    em=ct.convert(traced_profile, inputs=[ct.TensorType(name="audio",shape=audio.shape)],
        outputs=[ct.TensorType(name="embedding")],minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=True)
    em.save("Profile.mlpackage")
    # Two distinct segments from the same public recording. No user recordings enter CI.
    clips=[]
    for f in sorted(pathlib.Path("test_wavs").rglob("*.wav"))[1:]:
        x,sr=sf.read(f,always_2d=True)
        x=resample_poly(x.mean(1),22050,sr)
        if len(x)>=220500:
            clips=[x[:110250],x[110250:220500]]
            break
    if not clips:
        clips=[samples, samples[::-1].copy()]
    windows=torch.stack([torch.tensor(np.pad(x,(0,n-len(x))),dtype=torch.float32).reshape(1,1,n) for x in clips])
    target=torch.stack([encoder(w) for w in windows]).mean(0)
    assert target.shape==(1,256,1) and torch.isfinite(target).all() and target.std()>1e-6
    np.save("windows.npy",windows.numpy())
    for i,amount in enumerate([0.10,0.65,1.0]):
        strength=full*amount
        variation=full*0.5
        expected=model(audio,target,strength,variation).numpy()
        assert np.isfinite(expected).all() and np.std(expected)>1e-5 and not np.allclose(expected,audio.numpy())
        np.savez("Custom"+str(i)+".npz",audio=audio.numpy(),style=target.numpy(),strength=strength.numpy(),variation=variation.numpy(),expected=expected)

if not skip:
    # Core ML prediction and PyTorch execution must not share native thread state.
    import subprocess
    subprocess.run([sys.executable, "-c", """
import numpy as np
import coremltools as ct
ml = ct.models.MLModel("Tone.mlpackage", compute_units=ct.ComputeUnit.CPU_ONLY)
import pathlib
enc=ct.models.MLModel("Profile.mlpackage",compute_units=ct.ComputeUnit.CPU_ONLY)
profile=np.mean([enc.predict({"audio":w})["embedding"] for w in np.load("windows.npy")],axis=0)
assert profile.shape==(1,256,1) and np.isfinite(profile).all()
for datafile in sorted(pathlib.Path(".").glob("*.npz")):
    name=datafile.stem
    data = np.load(name+".npz")
    expected = data["expected"]
    selected=data["style"]
    if name.startswith("Custom"):
        np.testing.assert_allclose(profile,selected,atol=0.001,rtol=0.01)
        selected=profile
    actual = ml.predict({"audio":data["audio"],"style":selected,"strength":data["strength"],"variation":data["variation"]})["converted"]
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    error = np.linalg.norm(actual-expected)/np.linalg.norm(expected)
    print("relative waveform error",name,error,flush=True)
    assert error < 0.02
"""],check=True)
