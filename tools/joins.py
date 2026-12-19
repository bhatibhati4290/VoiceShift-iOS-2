import numpy as np, soundfile as sf, onnxruntime as ort
from pathlib import Path
for name,n in [('base',5120),('lite',2560)]:
    path=Path(name)
    x,sr=sf.read(path/'source.wav',dtype='float32')
    sp=np.fromfile(path/'TestVoice.bin',dtype='<f4')
    net=ort.InferenceSession(str(path/'Lite.onnx'),providers=['CPUExecutionProvider'])
    def run(w):
        state=np.zeros(int((path/'state.txt').read_text()),dtype=np.float32)
        out=[]
        for block in np.pad(w,(0,(-len(w))%n)).reshape(-1,n):
            y=net.run(None,{'input':np.concatenate((block,sp,state))})[0]
            out.append(y[:n])
            state=y[n:]
        return np.concatenate(out)[:len(w)]
    a=np.tile(x,4)
    raw=run(a)
    second=run(np.pad(a,(n//2,0)))[n//2:]
    fade=np.minimum(np.arange(n),n-np.arange(n))
    weight=np.tile(np.sin(np.pi/2*np.clip((fade-64)/192,0,1))**2,1+len(a)//n)[:len(a)]
    repaired=raw*weight+second*(1-weight)
    for tag,y in [('source',a),('raw',raw),('patched',repaired)]:
        d=np.abs(np.diff(y,prepend=0))
        edges=np.arange(n,len(y)-n,n)
        edges=np.array([i for i in edges if np.std(y[i-320:i+320])>.005])
        jumps=d[edges]
        nearby=np.array([np.mean(d[i-160:i+160]) for i in edges])
        print("CHECK",name,tag,len(edges),"mean jump/local",round(jumps.mean()/nearby.mean(),2),"p95 jump",np.percentile(jumps,95),"peak",np.max(abs(y)))
