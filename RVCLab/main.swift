import Foundation
setbuf(stdout,nil)
let root=URL(fileURLWithPath:CommandLine.arguments[1])
func raw(_ name:String)throws->[Float]{
    let data=try Data(contentsOf:URL(fileURLWithPath:"Models/"+name+".raw"))
    return data.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
}
do {
    let x=try raw("x"), ref=try raw("ref")
    print("Inputs",x.count,ref.count)
    let voice=try MeanEngine.embed(root,Array(ref.prefix(80000)))
    print("PASS voice")
    var waves=[[Float]]()
    for q in [true,false] {
        let model=try MeanEngine(root,voice,q)
        let first=try model.step(Array(x.prefix(2560)))
        precondition(first.isEmpty)
        let second=try model.step(Array(x[2560..<5120]))
        precondition(second.count==1600)
        let y=try model.convert(x)
        let energy=y.reduce(Float.zero){$0+$1*$1}
        precondition(y.count==x.count && y.allSatisfy{abs($0)<1} && energy>0.001 && y != x)
        print("PASS streaming",q,y.count,energy)
        waves.append(y)
    }
    var a=0.0,b=0.0,c=0.0
    for i in stride(from:0,to:x.count,by:320) {
        let pair=waves.map{ w in sqrt(Double(w[i..<min(i+320,w.count)].reduce(Float.zero){$0+$1*$1})) }
        a+=pair[0]*pair[1];b+=pair[0]*pair[0];c+=pair[1]*pair[1]
    }
    print("Envelope agreement",a/sqrt(b*c))
    precondition(a/sqrt(b*c)>0.6)
} catch {print("Mean error:",error.localizedDescription);exit(1)}
