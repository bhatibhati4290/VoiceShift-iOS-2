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
target=np.concatenate([speak('en+f2','I will tell you about my day this morning.'),speak('hi+f2','हम कल सुबह मिलेंगे।')])
t=time.perf_counter()
ref=encode(target);bank=norm(ref)
report('target',len(target)/16000,ref.shape,time.perf_counter()-t)

import io, re, pyarrow.parquet as pq, traceback
from rapidfuzz.distance import Levenshtein
# Public evaluation only. CoSHE by Soket Labs, Trelis CoSHE-500 CC BY-NC 4.0.
# No evaluation samples used in training or uploaded.
def samples(repo,count):
    url='https://huggingface.co/datasets/'+repo
    files=requests.get('https://huggingface.co/api/datasets/'+repo,timeout=20).json()['siblings']
    paths=[f['rfilename'] for f in files if f['rfilename'].endswith('.parquet')]
    report(repo,paths[:2])
    path=get(url+'/resolve/main/'+paths[0],'ds.parquet')
    rows=next(pq.ParquetFile(path).iter_batches(batch_size=count)).to_pylist()
    for row in rows:
        audio=next(v for v in row.values() if isinstance(v,dict) and v.get('bytes'))
        x,sr=sf.read(io.BytesIO(audio['bytes']),dtype='float32')
        if x.ndim>1:x=x.mean(1)
        x=resample_poly(x,16000,sr).astype('f')
        txt=max((s for s in row.values() if isinstance(s,str) and re.search('[ऀ-ॿ]',s)),key=len,default='')
        if txt:yield x,txt
def project(q):
    idx=np.argpartition(-(norm(q)@bank.T),3,axis=1)[:,:4]
    return ref[idx].mean(1)
def session(path):
    o=ort.SessionOptions();o.intra_op_num_threads=2
    return ort.InferenceSession(path,o,providers=['CPUExecutionProvider'])
def infer(s,x):return s.run(None,{s.get_inputs()[0].name:x[None].astype('f')})[0].squeeze()
def corr(a,b):return round(float(np.corrcoef(a.ravel(),b.ravel())[0,1]),5)
q=encode(en);h=project(q)
decoder=None
try:
    torch.onnx.export(voc,torch.from_numpy(h[None]),'fixed.onnx',input_names=['frames'],output_names=['audio'],dynamic_axes={'frames':{1:'n'},'audio':{2:'t'}},opset_version=17)
    d=session('fixed.onnx')
    for n in (9,24,49,len(h)):
        with torch.no_grad():base=voc(torch.from_numpy(h[None,:n])).numpy().ravel()
        out=infer(d,h[:n])
        report('decoder',n,len(out),corr(base,out),os.path.getsize('fixed.onnx'))
        assert len(out)==320*n and corr(base,out)>.999
    decoder=d
except Exception:traceback.print_exc()
def decode(h):
    if decoder:return infer(decoder,h)
    with torch.no_grad():return voc(torch.from_numpy(h[None])).numpy().ravel()
# Check both ONNX stages against original authors' inference on raw 16kHz audio.
class Layer6(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model=enc
    def forward(self,x):
        return self.model.extract_features(x,output_layer=6,ret_layer_results=False)[0]
net=Layer6().eval()
for param in net.parameters():param.requires_grad_(False)
def verify(dev,label):
    for x in [hi[:8000],en[:16000],mix[:32000]]:
        a=encode(x);b=infer(dev,x)
        report(label,len(x),a.shape,b.shape,corr(a,b),corr(project(a),project(b)),corr(decode(project(a)),decode(project(b))))
torch.onnx.export(net,torch.from_numpy(en[None,:16000]),'layer6.onnx',input_names=['wave'],output_names=['embedding'],dynamic_axes={'wave':{1:'t'},'embedding':{1:'n'}},opset_version=17)
report('encoder size',os.path.getsize('layer6.onnx'))
dev=session('layer6.onnx')
verify(dev,'fp32')
from onnxruntime.quantization import quantize_dynamic,QuantType
quantize_dynamic('layer6.onnx','small.onnx',weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul'])
report('small size',os.path.getsize('small.onnx'))
verify(session('small.onnx'),'int8')
