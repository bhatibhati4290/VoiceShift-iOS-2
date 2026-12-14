import sys
export_only = "--export-only" in sys.argv
import json, pathlib, torch, numpy as np, coremltools as ct
from model import Net
import soundfile as sf
from scipy.signal import resample_poly
torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
cfg = json.load(open("experiments/llvc/config.json"))
assert cfg["data"]["sr"] == 16000
net = Net(**cfg["model_params"]).eval()
variant = "llvc_hfg" if "--hfg" in sys.argv else "llvc"
stem = "VoiceHFG" if variant == "llvc_hfg" else "VoiceModel"
state = torch.load(f"llvc_models/models/checkpoints/{variant}/G_500000.pth", map_location="cpu", weights_only=True)
net.load_state_dict(state["model"])
n = 385 * 208  # 5 s plus 80 zero samples for LLVC alignment
x, sr = sf.read(sorted(pathlib.Path("test_wavs").rglob("*.wav"))[0], always_2d=True)
x = resample_poly(x.mean(axis=1), 16000, sr)
assert len(x) > 0
x = np.pad(x, (0, max(0, n-len(x))))
start = max(0, min(len(x)-n, int(np.abs(x).argmax())-n//2))
speech = torch.tensor(x[start:start+n], dtype=torch.float32).view(1,1,n)
with torch.no_grad():
    # A standalone clip discards next-window state. Strip only writes to
    # disjoint cache slices in a separate copy, keeping net as the oracle.
    import ast, sys, types
    class Stateless(ast.NodeTransformer):
        def visit_Assign(self, node):
            target = node.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in ("ctx", "ctx_buf"):
                return ast.copy_location(ast.Pass(), node)
            return node
    for name in ("cached_convnet", "model"):
        source = pathlib.Path(name + ".py").read_text()
        if name == "model":
            # Apply the decoder directly to all 385 chunks in this fixed window.
            start = source.index("            tgt = torch.zeros_like(tgt_ctx)")
            end = source.index("            tgt = tgt.reshape(B, T, C)", start)
            source = source[:start] + "            tgt, _, _ = tf_dec_layer(tgt_ctx, mem_ctx, self.chunk_size)\n" + source[end:]
        module = types.ModuleType(name)
        sys.modules[name] = module
        exec(compile(Stateless().visit(ast.parse(source)), name, "exec"), module.__dict__)
    fixed = module.Net(**cfg["model_params"]).eval()
    fixed.load_state_dict(state["model"])
    torch.testing.assert_close(fixed(speech), net(speech))
    reference = net(speech).numpy().reshape(-1)[:80000]
    assert np.isfinite(reference).all() and np.std(reference) > 1e-5
    assert not np.allclose(reference, speech.numpy().reshape(-1)[:80000])
    reference.astype("<f4").tofile(stem + ".f32")
    traced = torch.jit.trace(fixed, (speech,), check_trace=False)
    ml = ct.convert(traced, inputs=[ct.TensorType(name="audio", shape=speech.shape)],
        outputs=[ct.TensorType(name="converted")], minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32, skip_model_load=export_only, compute_units=ct.ComputeUnit.CPU_ONLY)
    if export_only:
        ml.save(stem + ".mlpackage")
        print('Graph exported. Numerical parity requires macOS.')
        sys.exit(0)
    for sample in (speech, speech * 0.35, torch.zeros_like(speech)):
        ref = net(sample).numpy()
        actual = ml.predict({"audio":sample.numpy()})["converted"]
        assert actual.shape == ref.shape == (1,1,n)
        assert np.isfinite(actual).all()
        print("peak absolute error", np.max(np.abs(actual-ref)))
        np.testing.assert_allclose(actual, ref, atol=0.001, rtol=0.01)
    ml.save(stem + ".mlpackage")
