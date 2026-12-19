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
