import Foundation
func read(_ path:String)throws->[Float]{
    let d=try Data(contentsOf:URL(fileURLWithPath:path))
    return d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
}
let dir=URL(fileURLWithPath:CommandLine.arguments[1])
let speaker=try TVTEngine.embed(dir,read("Models/ref.bin"))
let source=try read("Models/src.bin")
let expected=try read("Models/expected.bin")
let engine=try TVTEngine(dir,speaker,0)
for _ in 0..<2 {
    let start=Date()
    let y=try engine.convert(source)
    precondition(y.count==source.count && expected.count==y.count)
    var a=0.0,b=0.0,c=0.0
    for i in y.indices {
        let x=Double(y[i]),z=Double(expected[i])
        a+=x*z;b+=x*x;c+=z*z
    }
    print("TVT parity",a/sqrt(b*c),"duration",Double(y.count)/16000,"compute",-start.timeIntervalSinceNow)
    precondition(a/sqrt(b*c)>0.98)
}
