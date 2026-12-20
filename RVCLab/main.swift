import Foundation
setbuf(stdout,nil)
let dir=URL(fileURLWithPath:CommandLine.arguments[1],isDirectory:true)
func raw(_ name:String)throws->[Float] {
    let d=try Data(contentsOf:dir.appendingPathComponent(name+".raw"))
    return d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
}
func cosine(_ x:[Float],_ y:[Float])->Double {
    precondition(x.count==y.count)
    var a=0.0,b=0.0,c=0.0
    for i in x.indices {
        let u=Double(x[i]),v=Double(y[i])
        a+=u*v;b+=u*u;c+=v*v
    }
    return a/sqrt(b*c)
}
func env(_ x:[Float])->[Float] {
    stride(from:0,to:x.count,by:320).map{i in sqrt(x[i..<i+320].reduce(Float.zero){$0+$1*$1})}
}
do {
    let e=try RVCEngine(dir)
    let ref=try raw("ref"), x=try raw("x"), expected=try raw("y")
    let m=cosine(e.spec(1,ref),try raw("mel"))
    let v=cosine(try e.batch(0,[e.spec(0,ref)],192,{print($0)})[0],try raw("emb"))
    print("CHECK features",m,v)
    guard m>0.999,v>0.99 else {throw XError("Reference mismatch")}
    let y=try e.convert(source:x,reference:ref,full:false,prepared:true){print($0)}
    let score=cosine(env(y),env(expected))
    print("CHECK waveform",cosine(y,expected),"envelope",score,e.report)
    guard score>0.65 else {throw XError("Timing diverged from 1200 ms baseline")}
    let preview=try e.convert(source:x,reference:ref){print($0)}
    let match=cosine(env(preview),env(expected))
    print("CHECK preview",match,e.report)
    guard preview.count==80000,match>0.65,preview.allSatisfy({$0.isFinite && abs($0)<1}) else {throw XError("Preview mismatch")}
    let repeatPreview = try e.convert(source:x,reference:ref){_ in}
    precondition(e.referenceHit && cosine(preview,repeatPreview)>0.999)
    print("PASS reference cache")
    let original = try RVCEngine(URL(fileURLWithPath:FileManager.default.currentDirectoryPath).appendingPathComponent("Original"))
    let fp32 = try original.convert(source:x,reference:ref){_ in}
    let halfScore = cosine(env(fp32),env(preview))
    print("CHECK half vs full",halfScore,cosine(fp32,preview))
    guard halfScore > 0.98 else { throw XError("FP16 storage mismatch") }
    let fast = try e.convert(source:x,reference:ref,core:true,fast:true){print($0)}
    let similarity = cosine(env(fast),env(preview))
    print("CHECK native vs CPU",similarity,cosine(fast,preview),e.report)
    guard similarity>0.94,e.report.contains("Native Core ML") else {throw XError("Native codec comparison failed")}
    let sustained = try e.convert(source:x,reference:ref,core:true,fast:true,stress:true){print($0)}
    print("CHECK sustained",e.report)
    guard cosine(env(fast),env(sustained))>0.98, e.report.contains("late chunks"),e.report.contains("Native Core ML") else {throw XError("Window processing mismatch")}
    let live = try e.liveWindow(Array(x.prefix(38400)))
    precondition(live.contains { abs($0)>0.00001 })
    for step in [16640,19200,25600] {
        var dsp = MonitorDSP()
        let silent = dsp.push(Array(repeating:0,count:step+3840))
        precondition(silent.count == 38400)
        let muted = dsp.join(live,step:step,reference:ref)
        precondition(muted.1.allSatisfy{$0 == 0})
        for _ in 0..<2 {
            let frame = dsp.push(Array(x.prefix(step)))
            precondition(frame.count == 38400 && frame.allSatisfy{abs($0)<=0.951})
            let pair = dsp.join(live,step:step,reference:ref)
            precondition(pair.0.count == step && pair.1.count == step && pair.1.allSatisfy{abs($0)<=0.951})
        }
        print("PASS monitor DSP",step)
    }
    print("PASS native and repeated windows",similarity)
    let selected = try VoiceProfile.referenceBlocks(ref+ref+ref)
    precondition(selected.count == 128000 || selected.count == 80000)
    for f in Finish.allCases {
        let out = f.render(preview,reference:selected)
        precondition(out.count == preview.count && out.allSatisfy{$0.isFinite && abs($0)<1})
        precondition((out == preview) == (f == .original))
        print("PASS",f.rawValue,cosine(env(out),env(preview)))
    }
    let longer = try e.convert(source:x+x+x,reference:selected,longer:true,blend:true){print($0)}
    precondition(longer.count == 3*x.count && longer.allSatisfy{$0.isFinite && abs($0)<1})
    for input in [preview,longer] {
        let hd = try e.enhance(input)
        let second = try e.enhance(input)
        precondition(hd == second && e.enhancementReport.contains("cached"))
        let mono = stride(from:0,to:hd.count,by:3).map{hd[$0]}
        let alignment = cosine(env(input),env(mono))
        print("FlashSR alignment",alignment,hd.count,"sample correlation",cosine(input,mono))
        precondition(hd.count==input.count*3 && hd.allSatisfy{$0.isFinite && abs($0)<1} && alignment>0.95 && cosine(input,mono)>0.95)
        print("PASS FlashSR",alignment,hd.count)
    }
    print("PASS XVC",e.report)
} catch {print("XVC failed",error);exit(1)}
