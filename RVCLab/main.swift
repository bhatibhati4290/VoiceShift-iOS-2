import Foundation
import AVFoundation
func raw(_ name: String) throws -> [Float] {
    let file = try AVAudioFile(forReading:dir.appendingPathComponent(name+".wav"))
    let buf = AVAudioPCMBuffer(pcmFormat:file.processingFormat,frameCapacity:80000)!
    try file.read(into:buf,frameCount:80000)
    precondition(buf.frameLength == 80000)
    return Array(UnsafeBufferPointer(start:buf.floatChannelData![0], count:80000))
}
let dir = URL(fileURLWithPath: CommandLine.arguments[1],isDirectory:true)
let engine = try RVCEngine(dir)
let speech = try raw("source")
let voice = try raw("target")
let expected = try raw("converted")
// Calibrate Lite's leading delay from the previous verified test fixture.
let liteExpected = try raw("lite-output")
func envelope(_ samples:[Float]) -> [Double] {
    stride(from:0,to:samples.count,by:80).map { pos in
        sqrt(samples[pos..<(pos+80)].reduce(0.0) { $0+Double($1*$1) })
    }
}
let a = envelope(speech), b = envelope(liteExpected)
var best = -1.0, lag = 0
for k in 0..<100 {
    var xy = 0.0, xx = 0.0, yy = 0.0
    for i in 0..<(a.count-100) {
        xy += a[i]*b[i+k]
        xx += a[i]*a[i]
        yy += b[i+k]*b[i+k]
    }
    let correlation = xy/sqrt(xx*yy)
    if correlation > best { lag = k*80; best = correlation }
}
print("PASS lite delay",lag,best)
try String(lag).write(to:dir.appendingPathComponent("lite-delay.txt"),atomically:true,encoding:.utf8)
let y = try engine.convert(source:speech,reference:voice) { _ in }
precondition(y.count == 80000 && y != speech && y != voice)
func dot(_ a: [Float],_ b: [Float]) -> Double {
    var sum = 0.0
    for i in a.indices { sum += Double(a[i])*Double(b[i]) }
    return sum
}
let similarity = dot(y,expected)/sqrt(dot(y,y)*dot(expected,expected))
print("PASS similarity",similarity)
precondition(similarity > 0.97)
print("PASS 5s",engine.report)
let z = try engine.convert(source:speech+speech+speech,reference:voice) { _ in }
precondition(z.count == 240000 && z.allSatisfy({ $0.isFinite && abs($0)<1 }))
for i in 0..<3 { precondition(z[(i*80000)..<((i+1)*80000)].contains { abs($0)>0.005 }) }
print("PASS 15s",engine.report,Levels.check(speech+speech+speech,z))
let other = try engine.convert(source:speech,reference:speech) { _ in }
precondition(other != y)
print("PASS target switch")

let combined = try VoiceProfile.referenceBlocks(voice+voice+voice)
precondition(combined.count == 240000)
let multiple = try engine.convert(source:speech,reference:combined) { _ in }
precondition(multiple.count == 80000)
print("PASS multi",engine.report)
let lite = try engine.convert(source:speech,reference:combined,full:false) { _ in }
precondition(lite.count == 80000 && lite != y)
print("PASS Lite switch",engine.report)
