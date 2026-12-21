import numpy as np, subprocess, time, os, requests, hashlib
from scipy.io import wavfile
from scipy.signal import resample_poly
import onnxruntime as ort
def speak(lang,line):
    subprocess.run(['espeak-ng','-v',lang,'-s','145','-w','s.wav',line],check=True)
    sr,x=wavfile.read('s.wav')
    return resample_poly(x.astype('f')/32768,16000,sr).astype('f')
def report(*args):print('RESULT',*args)
def get(url,name):
    subprocess.run(['curl','-fsSL','--retry','3',url,'-o',name],check=True)
    return name
repo='TigreGotico/voiceclonnx-knn-vc'
def model(name):
    path=get('https://huggingface.co/'+repo+'/resolve/main/'+name,name)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    s=ort.InferenceSession(path,opts,providers=['CPUExecutionProvider'])
    report(name,hashlib.sha256(open(path,'rb').read()).hexdigest(),[(v.name,v.shape) for v in s.get_inputs()+s.get_outputs()])
    return s
import torch,sys
torch.set_num_threads(2)
sys.path.insert(0,'official')
from hifigan.models import Generator
from hifigan.utils import AttrDict
from wavlm.WavLM import WavLM,WavLMConfig
import json
def checkpoint(name):
    return torch.load(get('https://github.com/bshall/knn-vc/releases/download/v0.1/'+name,name),map_location='cpu',weights_only=True)
cfg=AttrDict(json.load(open('official/hifigan/config_v1_wavlm.json')))
voc=Generator(cfg)
voc.load_state_dict(checkpoint('prematch_g_02500000.pt')['generator'])
voc.eval()
voc.remove_weight_norm()
ck=checkpoint('WavLM-Large.pt')
enc=WavLM(WavLMConfig(ck['cfg']))
enc.load_state_dict(ck['model'])
del ck
enc.eval()
@torch.inference_mode()
def encode(x):
    return enc.extract_features(torch.from_numpy(x[None]),output_layer=6,ret_layer_results=False)[0][0].numpy()
def norm(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-7)
def convert(x):
    q=encode(x)
    idx=np.argpartition(-(norm(q)@bank.T),3,axis=1)[:,:4]
    h=ref[idx].mean(1)
    with torch.inference_mode():
        return voc(torch.from_numpy(h[None])).squeeze().numpy()
def read(name):
    path=get('https://raw.githubusercontent.com/bshall/knn-vc/master/egs/'+name+'.wav',name+'.wav')
    sr,x=wavfile.read(path)
    return resample_poly(x.astype('f'),16000,sr)
en=speak('en-us','Please send me a text after the meeting. I will write you a letter tomorrow.')
hi=speak('hi','हम बोल नहीं पाते हम लिख के बता देंगे हम टेक्स्ट पे लिख देंगे हम लव लेटर लिख देंगे')
mix=speak('hi','कल मीटिंग के बाद मुझे टेक्स्ट कर देना प्लीज। मेरी आवाज आ रही है क्या')
try:
    import soundfile as sf
    path='clean.tgz'
    import tarfile,io
    with tarfile.open(path) as tf:
        clips=[]
        for item in tf:
            if item.name.endswith('.flac'):
                clips.append(sf.read(io.BytesIO(tf.extractfile(item).read()),dtype='float32')[0])
                if sum(map(len,clips))>=400000:break
    target=np.concatenate(clips)[:400000]
    report('LibriSpeech',item.name)
except Exception as e:
    report('synthetic reference',str(e))
    target=np.tile(speak('en+f3','When the weather is warm we like to visit our friends and talk about music and travel. Please bring a glass of water to the table.'),4)[:400000]
t=time.perf_counter()
ref=encode(target);bank=norm(ref)
report('target',len(target)/16000,ref.shape,time.perf_counter()-t)
pairs=[]
for label,x in [('en',en),('hi',hi),('mix',mix)]:
    t=time.perf_counter()
    y=convert(x)
    assert np.isfinite(y).all() and y.std()>1e-6
    report(label,'seconds',len(x)/16000,len(y)/16000,'rtf',(time.perf_counter()-t)*16000/len(x),'rms',y.std())
    pairs.append((label,x,y))
for n in [3200,8000,16000]:
    times=[]
    for i in range(12):
        t=time.perf_counter();y=convert(hi[i*1600:i*1600+n]);times.append(time.perf_counter()-t)
    report('window',n/16,'output',len(y)/16,'ms mean/max',np.mean(times)*1000,max(times)*1000)
from faster_whisper import WhisperModel
asr=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=3)
for label,x,y in pairs:
    for mode,z in [('source',x),('converted',y)]:
        seg,_=asr.transcribe(z.astype('f')/(np.max(abs(z))+1e-6),language='en' if label=='en' else 'hi',beam_size=2,condition_on_previous_text=False,temperature=0)
        report(label,mode,' '.join(a.text for a in seg))
