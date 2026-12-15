"""Offline CI comparison on public speech only. No user audio or app integration."""
import os, sys, subprocess, csv
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, lfilter
import torch

root = Path.cwd()
out = root / "listening"
out.mkdir(exist_ok=True)
sr = 22050
length = sr*5
speakers = {}
ids = []
for sex in ("M","F"):
    samples = []
    for row in Path("LibriSpeech/SPEAKERS.TXT").read_text().splitlines():
        fields = [s.strip() for s in row.split("|")]
        if fields[1:3] != [sex,"dev-clean"]: continue
        blocks = []
        for path in sorted((Path("LibriSpeech/dev-clean")/fields[0]).rglob("*.flac")):
            x,rate = sf.read(path)
            blocks.append(x)
            if sum(map(len,blocks)) >= rate*25: break
        x = resample_poly(np.concatenate(blocks),sr,rate)
        if len(x) < length*5: continue
        samples.append(x)
        ids.append(fields[0])
        if len(samples)==2: break
    speakers[sex] = samples

def normalize(x, level):
    return x*min(8,level/max(np.sqrt(np.mean(x*x)),1e-6),0.87/max(abs(x)))

def scale(x,limit):
    active=np.sort(np.sqrt(np.mean(x.reshape(-1,441)**2,axis=1)))[225]
    return x*min(limit,0.055/max(active,1e-6),0.85/max(abs(x)))

def write(path,x):
    assert np.isfinite(x).all() and np.std(x)>0.0001 and 4.8*sr<len(x)<5.2*sr
    sf.write(path,normalize(x,0.065),sr)

# Reuse the exact model class and weights from the V13 exporter.
os.chdir("ov")
sys.path.insert(0,str(root/"ov"))
code=(root/"tools/export_openvoice.py").read_text().split("samples,sr=sf.read")[0]
ns={}
exec(code.replace("import coremltools as ct",""),ns)
model=ns["model"]
os.chdir(root)
def tensor(x):
    return torch.tensor(np.pad(x,(0,431*256-len(x))),dtype=torch.float32).reshape(1,1,-1)
cases={}
for sex in ("M","F"):
    x=speakers[sex][0][:length]
    a=np.exp(-2*np.pi*75/sr)
    source=scale(lfilter([a,-a],[1,-a],x),5)
    sf.write("source"+sex+".wav",source,sr,subtype="FLOAT")
    target=speakers[sex][1]
    sf.write("target"+sex+".wav",target[:2*length],sr,subtype="FLOAT")
    chunks=[scale(y,8) for y in np.split(target[:2*length],2)]
    with torch.no_grad():
        style=torch.stack([model.profile(tensor(y))[1] for y in chunks]).mean(0)
    cases[sex]=(source,style,target[3*length:5*length])
for src in cases:
    for dst in cases:
        source=cases[src][0]
        folder=out/(src+"-to-"+dst)
        folder.mkdir(exist_ok=True)
        for percent in (50,75,100):
            with torch.no_grad():
                y=model(tensor(source),cases[dst][1],torch.full((1,1,1),percent/100),torch.full((1,1,1),0.5))
            write(folder/f"OpenVoice-{percent}.wav",y.numpy().ravel()[:length])
        print("Seed Tiny",src,dst,flush=True)
        temp=root/("render"+src+dst)
        subprocess.run([sys.executable,"inference.py","--source",str(root/("source"+src+".wav")),
            "--target",str(root/("target"+dst+".wav")),"--output",str(temp),
            "--checkpoint","DiT_uvit_tat_xlsr_ema.pth","--config","config_dit_mel_seed_uvit_xlsr_tiny.yml",
            "--diffusion-steps","10","--fp16","False"],cwd="seed",check=True)
        y,rate=sf.read(next(temp.glob("*.wav")))
        assert rate==sr
        write(folder/"Seed-Tiny.wav",y)
from resemblyzer import VoiceEncoder
encoder=VoiceEncoder(device="cpu")
def vector(x):
    return encoder.embed_utterance(resample_poly(normalize(x,0.065),16000,sr).astype(np.float32))
with (out/"scores.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(["case","engine","target_cosine","source_cosine"])
    for folder in sorted(out.glob("*-to-*")):
        source=vector(cases[folder.name[0]][0])
        target=vector(cases[folder.name[-1]][2])
        for path in sorted(folder.glob("*.wav")):
            v=vector(sf.read(path)[0])
            row=[folder.name,path.stem,round(float(v@target),4),round(float(v@source),4)]
            print("SCORE",*row)
            writer.writerow(row)
(out/"Readme.txt").write_text("Converted samples only. Compare files within each folder. M and F follow corpus metadata. Each folder uses one source and one different target reader. Resemblyzer cosine measures similarity to held-out target speech and input, not naturalness. OpenVoice is a Python approximation of Custom A. Seed Tiny uses 10 steps.\nAdapted from LibriSpeech dev-clean by V. Panayotov, G. Chen, D. Povey and S. Khudanpur, https://www.openslr.org/12/ CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Reader IDs in source/target pairs: "+", ".join(ids))
