"""Package one trusted local 40 kHz RVC v2 F0 voice for VoiceShift 7."""
import sys, subprocess, tempfile, shutil
from pathlib import Path

def run():
    if len(sys.argv) == 1:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        files = [filedialog.askopenfilename(title=title, filetypes=[(title,pattern)]) for title,pattern in
                 [('Select your trained RVC v2 weights','*.pth'),('Select the matching added IVF index','*.index')]]
        if not all(files): return
    else:
        files = sys.argv[1:]
    if len(files) != 2: raise SystemExit("Supply a .pth and matching .index.")
    weights, index = [Path(f).resolve(strict=True) for f in files]
    result = weights.with_suffix('.onnx')
    if result.exists(): raise SystemExit("Output already exists. Rename or move the previous ONNX file first.")
    with tempfile.TemporaryDirectory() as temp:
        def invoke(*args):
            subprocess.run(args,cwd=temp,check=True)
        invoke("git","init","-q")
        invoke("git","fetch","--depth=1","https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git","9f2f0559e6932c10c48642d404e7d2e771d9db43")
        invoke("git","checkout","--detach","FETCH_HEAD")
        shutil.copyfile(Path(__file__).with_name("export_rvc7.py"),Path(temp)/"convert.py")
        invoke(sys.executable,"convert.py",str(weights),str(index),str(result))
    print("Ready to copy to iPhone:", result)

if __name__ == "__main__":
    run()
