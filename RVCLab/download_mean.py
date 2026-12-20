import hashlib, json, os, subprocess
repo='kiarina/MeanVC2-ONNX'
rev='2db97430c6e315a819daa30e255e14615205a3d1'
def get(url,path):
    print(path,flush=True)
    subprocess.run(['curl','-fLsS','--retry','3','--max-time','420',url,'-o',path],check=True)
def fetch(name):
    get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+name,os.path.basename(name))
fetch('manifest.json')
files=json.load(open('manifest.json'))['files']
print(list(files),flush=True)
get('https://huggingface.co/api/models/'+repo+'/tree/'+rev+'/licenses','licenses.json')
licenses=json.load(open('licenses.json'))
print(licenses,flush=True)
fetch('NOTICE')
for item in licenses:
    if item['type']=='file': fetch(item['path'])
os.remove('licenses.json')
for name in ['speaker/speaker.int8.onnx','gtm.onnx','fbank.onnx']+[n+q+'.onnx' for n in ['asr','dit','vocos'] for q in ['', '.int8']]:
    fetch(name)
    with open(os.path.basename(name),'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest()==files[name]['sha256']
