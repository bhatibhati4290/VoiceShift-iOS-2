import numpy as np, soundfile as sf, onnxruntime as ort
from pathlib import Path
import subprocess,re,difflib
from faster_whisper import WhisperModel
asr=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=3)
def words(x):return re.findall('[a-z]+',x.lower())
def transcript(x):return " ".join(s.text for s in asr.transcribe(np.asarray(x,dtype=np.float32),language='en',temperature=0,condition_on_previous_text=False)[0])
def lift(x):
    rms=np.sqrt(np.mean(x.reshape(-1,320)**2,1))
    normal=sorted(rms)[225]
    smooth=1.
    y=x.copy()
    for i in range(len(rms)):
        peak=max(rms[max(0,i-3):i+4])
        gain=1 if peak<normal*.04 else max(1,min(2,np.sqrt(normal/max(.0001,peak))))
        for j in range(i*320,(i+1)*320):
            smooth+=(gain-smooth)*.001
            y[j]*=smooth
    return y*min(1,.9/max(abs(y)))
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

    score=[0,0]
    count=0
    for sentence in ["When will you be back? I wanted to ask about your trip.","Please bring two blue cups and a glass of cold water.","Can you call me back before the last train leaves tonight?","I sent you a message this morning but you didn't reply.","Don't forget to pick up the keys on your way home.","The meeting starts at nine and ends at half past ten."]:
        subprocess.run(['espeak-ng','-v','en-us','-s','155','-w','example.wav',sentence],check=True)
        subprocess.run(['sox','example.wav','-r','16000','in.wav','pad','0','5','trim','0','5'],check=True)
        x=sf.read('in.wav',dtype='float32')[0]
        x*=min(6,.75/max(abs(x)))
        original=words(transcript(x))
        count+=len(original)
        for i,clip in enumerate([x,lift(x)]):
            y=run(np.pad(clip,(0,240)))[240:]
            result=words(transcript(y*min(8,.86/max(abs(y)))))
            score[i]+=sum(m.size for m in difflib.SequenceMatcher(None,original,result).get_matching_blocks())
            print("RESULT",name,i," ".join(result))
    print("CHECK",name,"off/on",score,"of",count)
