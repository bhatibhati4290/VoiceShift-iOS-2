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

let quiet=(0..<80000).map{ source[$0 % source.count]*0.03 }
let adjusted=VoiceGain.adjusted(quiet)
var liveGain=VoiceGain()
var streamed=[Float]()
engine.reset()
var direct=[Float]()
for i in stride(from:0,to:80000,by:1600) {
    let block=liveGain.process(Array(quiet[i..<i+1600]))
    streamed+=block
    direct+=try engine.step(block)
}
precondition(streamed==adjusted && VoiceGain.level(adjusted)>VoiceGain.level(quiet))
precondition(VoiceGain.adjusted([Float](repeating:0,count:1600)).allSatisfy{$0==0})
precondition(VoiceGain.adjusted([Float](repeating:10,count:1600)).allSatisfy{abs($0)<0.95})
let offline=try engine.convert(adjusted)
let silence=[Float](repeating:0,count:80000)
let check=VoiceGain.report(adjusted,silence)
print("DSP check",check,VoiceGain.level(quiet),VoiceGain.level(adjusted),direct.count)
precondition(offline.count==80000 && direct.count>=76800 && direct.count<=80000)
let delta=zip(offline,direct).map{abs($0-$1)}.max()!
print("live prefix max difference",delta)
precondition(delta<0.001)
