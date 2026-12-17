import torch, torchaudio, numpy as np, onnxruntime as ort
from torch.nn import functional as F
from huggingface_hub import hf_hub_download
from infer.lib.rmvpe import E2E, MelSpectrogram
from pathlib import Path

rev="e6d0c1a17da07c33557852f9dfa2bd44cc75737d"
path=hf_hub_download("lj1995/VoiceConversionWebUI","rmvpe.pt",revision=rev)
mel=MelSpectrogram(False,128,16000,1024,160,None,30,8000)
class Pitch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model=E2E(4,1,(2,2))
        self.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.down=torchaudio.transforms.Resample(22050,16000)
        basis=torch.fft.rfft(torch.eye(1024)).T
        self.register_buffer("filters",(torch.cat([basis.real,basis.imag])*torch.hann_window(1024))[:,None])
        self.register_buffer("bank",mel.mel_basis)
        self.register_buffer("bins",torch.arange(360).float())
    def decode(self,m):
        h=self.model(F.pad(m,(0,11)))[0,:500]
        peak,idx=h.max(1)
        weights=h*((self.bins-idx[:,None].float()).abs()<=4).float()
        cents=(weights*(20*self.bins+1997.3794084376191)).sum(1)/weights.sum(1).clamp(min=1e-8)
        return torch.where(peak>0.03,10*torch.pow(2.0,cents/1200),torch.zeros_like(peak))
    def forward(self,x):
        a=self.down(x.view(1,-1))
        z=F.conv1d(F.pad(a[:,None],(512,512),mode="reflect"),self.filters,stride=160)
        mag=(z[:,:513].square()+z[:,513:].square()).sqrt()
        return self.decode((self.bank@mag).clamp(min=1e-5).log())

with torch.no_grad():
    net=Pitch().eval()
    x=0.2*torch.sin(torch.arange(110250)*2*torch.pi*180/22050)
    name="Pitch.onnx"
    torch.onnx.export(net,x,name,input_names=["input"],output_names=["output"],opset_version=17)
    session=ort.InferenceSession(name,providers=["CPUExecutionProvider"])
    for freq in [120,180,260]:
        phase=torch.arange(110250)*2*torch.pi*freq/22050
        x=.2*phase.sin()+.1*(2*phase).sin()+.05*(3*phase).sin()
        ref=net.decode(mel(net.down(x[None]))).numpy()
        y=session.run(None,{"input":x.numpy()})[0]
        print("RMVPE",freq,np.median(y),np.mean(abs(ref-y)),flush=True)
        assert y.shape==(500,) and np.isfinite(y).all() and abs(np.median(y)-freq)<5 and np.mean(abs(ref-y))<2
Path("Pitch-Notice.txt").write_text("RMVPE from lj1995/VoiceConversionWebUI rmvpe.pt "+rev+" via RVC-Project/Retrieval-based-Voice-Conversion-WebUI (MIT). Converted to ONNX with integrated resampling, mel analysis and pitch decoding.")
