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
    guard score>0.93 else {throw XError("Python mismatch")}
    let preview=try e.convert(source:x,reference:ref){print($0)}
    let match=cosine(env(preview),env(expected))
    print("CHECK preview",match,e.report)
    guard preview.count==80000,match>0.80,preview.allSatisfy({$0.isFinite && abs($0)<1}) else {throw XError("Preview mismatch")}
    let selected = try VoiceProfile.referenceBlocks(ref+ref+ref)
    precondition(selected.count == 128000 || selected.count == 80000)
    for f in Finish.allCases {
        let out = f.render(preview,reference:selected)
        precondition(out.count == preview.count && out.allSatisfy{$0.isFinite && abs($0)<1})
        precondition((out == preview) == (f == .original))
        print("PASS",f.rawValue,cosine(env(out),env(preview)))
    }
    let longer = try e.convert(source:x,reference:selected,longer:true){print($0)}
    precondition(longer.count == x.count && longer.allSatisfy{$0.isFinite && abs($0)<1})
    print("PASS XVC",e.report)
} catch {print("XVC failed",error);exit(1)}
