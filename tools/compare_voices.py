from pathlib import Path
import onnxruntime as ort
import csv
src = Path("export_openvoice.py").read_text().split("samples,sr=sf.read")[0].replace("import coremltools as ct","")
exec(compile(src, "export_openvoice.py","exec"))
options=ort.SessionOptions()
options.intra_op_num_threads=2
session=ort.InferenceSession("quality.onnx", options, providers=["CPUExecutionProvider"])
def score(x):
    wave=resample_poly(x,320,441).astype(np.float32)[None]
    return float(session.run(None,{"wave":wave})[0].item())
def level(x):
    peak=np.abs(x).max()
    active=np.percentile(np.sqrt(np.mean(x.reshape(-1,441)**2,axis=1)),90)
    return x*min(8,0.105/max(active,1e-5),0.89/max(peak,1e-5))
names=["en-india","en-us","en-au","en-br","en-default","en-newest","es","fr","jp","kr"]
voices=torch.stack([weights("base_speakers/ses/"+k+".pth").reshape(256) for k in names])
print("SIMILARITY",torch.nn.functional.normalize(voices).mm(torch.nn.functional.normalize(voices).T).tolist())
folder=Path("listen")
folder.mkdir(exist_ok=True)
clips=[]
for f in sorted(Path("test_wavs").rglob("*.wav")):
    x,sr=sf.read(f,always_2d=True)
    x=resample_poly(x.mean(1),22050,sr)[:110250]
    if len(x)<110250 or np.std(x)<0.002: continue
    clips.append(x)
    if len(clips)==3: break
assert clips
with torch.no_grad(),open(folder/"scores.csv","w") as out:
    writer=csv.writer(out)
    writer.writerow(["clip","preset","strength","utmos","peak"])
    for j,x in enumerate(clips):
        print("SOURCE",j,score(level(x)))
        audio=torch.tensor(np.pad(x,(0,n-len(x))),dtype=torch.float32).reshape(1,1,n)
        for k,v in zip(names,voices):
            model.india.copy_(v.reshape(1,256,1))
            for strength in (80,100):
                y=model(audio,torch.zeros(1,1,1),torch.ones(1,1,1)*(strength/100)).numpy().reshape(-1)[:110250]
                assert np.isfinite(y).all() and np.std(y)>1e-5
                y=level(y)
                value=round(score(y),4)
                print("RESULT",j,k,strength,value)
                writer.writerow([j,k,strength,value,float(np.max(abs(y)))])
                sf.write(folder/f"{j}-{k}-{strength}.wav",y,22050)
