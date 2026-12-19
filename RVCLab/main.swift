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
