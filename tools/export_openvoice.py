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
    def forward(self,audio,style,strength):
        x = F.pad(audio,(384,384),mode="reflect")
        re, im = F.conv1d(x,self.kernel,stride=256).chunk(2,1)
        spec = torch.sqrt(re*re+im*im+1e-6)
        src = self.model.ref_enc(spec.transpose(1,2).contiguous()).unsqueeze(-1)
        tgt = style
        tgt = tgt + (1.0-strength)*(src-tgt)
        mask = torch.ones((1,1,431))
        enc = self.model.enc_q
        zero = torch.zeros_like(src)
        m, logs = enc.proj(enc.enc(enc.pre(spec),mask,g=zero)).chunk(2,1)
        z = m + self.noise*torch.exp(logs)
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
presets = {"India":"en-india","US":"en-us","Nova":"en-newest","Rowan":"en-br","Atlas":"en-au","Hana":"jp"}
def voice(key):
    return weights("base_speakers/ses/"+key+".pth").reshape(1,256,1).float()
style=voice("en-india")
full=torch.ones(1,1,1)
variants = [(name+suffix,key,suffix) for suffix in ("","Soft") for name,key in presets.items()]
with torch.no_grad():
    ref=model(audio,style,full)
    assert ref.shape==audio.shape and torch.isfinite(ref).all() and ref.std()>1e-5
    commons.fused_add_tanh_sigmoid_multiply=gate
    torch.testing.assert_close(model(audio,style,full),ref)
    traced=torch.jit.trace(model,(audio,style,full),check_trace=False)
    skip=sys.platform!="darwin"
    ml=ct.convert(traced,inputs=[ct.TensorType(name="audio",shape=audio.shape),ct.TensorType(name="style",shape=style.shape),ct.TensorType(name="strength",shape=full.shape)],
                  outputs=[ct.TensorType(name="converted")],minimum_deployment_target=ct.target.iOS18,
                  compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=True)
    for i,(name,key,suffix) in enumerate(variants):
        selector=voice(key)
        if not suffix: selector.numpy().astype("<f4").tofile(name+".voice")
        strength=full if not suffix else full*0.8
        expected=model(audio,selector,strength).numpy()
        if suffix:
            original=np.load(name[:-4]+".npz")["expected"]
            assert not np.allclose(expected,original)
        assert np.isfinite(expected).all() and np.std(expected)>1e-5 and not np.allclose(expected,audio.numpy())
        if i: assert not np.allclose(expected,ref.numpy())
        np.savez(name+".npz",audio=audio.numpy(),style=selector.numpy(),strength=strength.numpy(),expected=expected)
        expected.reshape(-1)[:110250].astype("<f4").tofile(name+".f32")
        sf.write(name+".wav",expected.reshape(-1)[:110250],22050)
    ml.save("Tone.mlpackage")

if not skip:
    # Core ML prediction and PyTorch execution must not share native thread state.
    import subprocess
    subprocess.run([sys.executable, "-c", """
import numpy as np
import coremltools as ct
ml = ct.models.MLModel("Tone.mlpackage", compute_units=ct.ComputeUnit.CPU_ONLY)
import pathlib
for datafile in sorted(pathlib.Path(".").glob("*.npz")):
    name=datafile.stem
    data = np.load(name+".npz")
    expected = data["expected"]
    actual = ml.predict({"audio":data["audio"],"style":data["style"],"strength":data["strength"]})["converted"]
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    error = np.linalg.norm(actual-expected)/np.linalg.norm(expected)
    print("relative waveform error",name,error,flush=True)
    assert error < 0.02
"""],check=True)
