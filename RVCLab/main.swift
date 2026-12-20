import Foundation
setbuf(stdout,nil)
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

let stable=SteadyInput.full(quiet)
let start3=Date()
let t3=try engine.convert(stable)
print("Steady 5s compute", -start3.timeIntervalSinceNow,SteadyInput.summary(quiet))
var blend=Consonants()
let mixed=blend.add(stable,to:t3)
var chain=SteadyInput(),filter=Consonants()
var live3=[Float](),pending=[[Float]]()
engine.reset()
for i in stride(from:0,to:80000,by:1600) {
    let z=chain.apply(Array(quiet[i..<i+1600]))
    pending.append(z)
    let w=try engine.step(z)
    if !w.isEmpty {live3+=filter.add(pending.removeFirst(),to:w)}
}
let err3=zip(live3,mixed).map{abs($0-$1)}.max()!
print("Test 3 live", live3.count,err3,"peak",mixed.map{abs($0)}.max()!)
precondition(live3.count>=76800 && err3<0.001 && mixed.allSatisfy{$0.isFinite && abs($0)<=0.97})
precondition(SteadyInput.full(silence)==silence && VoiceGain.level(stable)>VoiceGain.level(quiet))
var hf=Consonants()
let tone=(0..<1600).map{Float(sin(Double($0)*2*Double.pi*5500/16000)*0.1)}
precondition(VoiceGain.level(hf.add(tone,to:Array(silence.prefix(1600))))>0.005)

for clarity in [false,true] {
    let t=Date()
    let result=Hybrid.offline(stable,t3,clarity:clarity)
    let elapsed = -t.timeIntervalSinceNow
    var dsp=Hybrid(), replay=[Float]()
    for i in stride(from:0,to:80000,by:1600) {
        replay+=dsp.render(Array(stable[i..<i+1600]),Array(t3[i..<i+1600]),clarity:clarity)
    }
    let diff=zip(replay.dropFirst(160),result).map{abs($0-$1)}.max()!
    let bypass=Hybrid.offline(stable,stable,clarity:clarity)
    let residual=zip(stable,bypass).map{abs($0-$1)}.max()!
    let change=zip(result,t3).map{abs($0-$1)}.max()!
    print("Hybrid clarity",clarity,"time",elapsed,"stream error",diff,"reconstruction",residual,"change",change,"RMS",VoiceGain.level(result))
    precondition(result.count==80000 && replay.count==80000 && diff<0.0001 && residual<0.0001 && change>0.0001)
    precondition(result.allSatisfy{$0.isFinite && abs($0)<=0.961} && VoiceGain.level(result)>0.0001)
    precondition(Hybrid.offline(silence,silence,clarity:clarity)==silence)
}
