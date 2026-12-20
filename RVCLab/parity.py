# Compare native streaming with ASLP's pinned VCRunner methods using identical graphs and noise.
import numpy as np, torch, torch.nn.functional as F, onnxruntime as ort
from torchaudio.compliance import kaldi
from types import SimpleNamespace
import ast
torch.set_num_threads(1)
src=ast.parse(open("upstream.py").read())
cls=next(x for x in src.body if isinstance(x,ast.ClassDef) and x.name=="VCRunner")
cls.body=[f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name in ["_init_cache","_encode_chunk","_vc_step","_decode_mel","process_chunk"]]
cls.bases=[];cls.decorator_list=[]
exec(compile(ast.Module(body=[cls],type_ignores=[]),"upstream.py","exec"))
v=VCRunner()
v.device="cpu"
v._asr_offset_init=v._required_cache_size=8
v._asr_offset_step=4
v._bn_window=19;v._bn_stride=16
v.chunk_size=12;v.block_size=4
v.vocoder_overlap=2;v.vocoder_wav_pad=0;v.vocoder_wav_overlap=160
v.down_linspace=torch.linspace(1,0,160);v.up_linspace=torch.linspace(0,1,160)
v._init_cache()
opts=ort.SessionOptions();opts.intra_op_num_threads=2
sessions={n:ort.InferenceSession('Payload/RVCLab.app/'+n+'.onnx',opts,providers=['CPUExecutionProvider']) for n in ['asr','gtm','dit','vocos']}
def run(name,**kw):
    s=sessions[name]
    return dict(zip([i.name for i in s.get_outputs()],s.run(None,kw)))
def asr(*args):
    o=run('asr',**dict(zip(['xs','offset','required_cache_size','att_cache','cnn_cache'],[a.numpy() for a in args])))
    return [torch.from_numpy(o[k]) for k in ('bn','new_att_cache','new_cnn_cache')]
v.asr=asr
v.vc_spk_emb=np.fromfile('voice.raw','f').reshape(1,256)
v.vc_gtm_kv=run('gtm',spks=v.vc_spk_emb)
keys=[c+'_cache'+str(i) for i in range(4) for c in 'kv']
def flow(x,t,r,cond,spks,offset,kv_cache,gtm_kv,**kw):
    kv=kv_cache or {k:np.zeros((1,2,0,64),'f') for k in keys}
    o=run('dit',x=x.numpy(),t=t.numpy(),r=r.numpy(),cond=cond.numpy(),spks=spks,offset=np.array(offset,dtype='int64'),**kv,**gtm_kv)
    return torch.from_numpy(o['u']),{k:o['new_'+k] for k in keys}
v.vc=flow
v.vocoder=SimpleNamespace(decode=lambda mel:torch.from_numpy(run('vocos',mel=mel.numpy())['wav']))
noise=iter(np.fromfile('noise.raw','f').reshape(-1,1,16,80))
torch.randn=lambda *a,**kw:torch.from_numpy(next(noise).copy())
x=np.fromfile('Models/x.raw','f')
output=[]
for frame in np.pad(x,(0,2560*40-len(x))).reshape(-1,2560):
    w=v.process_chunk(frame)
    if w is not None: output.extend(w)
    if len(output)>=len(x):break
y=np.array(output[:len(x)])
z=np.maximum(0,np.abs(y)-.72)/.24
y=np.where(z>0,np.sign(y)*(.72+.24*z/(1+z)),y)
native=np.fromfile('native.raw','f')
def env(a):return np.linalg.norm(a.reshape(-1,320),axis=1)
corr=lambda a,b:float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
print('Upstream waveform and envelope',corr(native,y),corr(env(native),env(y)))
assert corr(env(native),env(y))>.98 and corr(native,y)>.80
print('PASS upstream loop')
