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
let voice = try raw("reference")
let expected = try raw("converted")
func envelope(_ samples:[Float]) -> [Double] {
    stride(from:0,to:samples.count,by:320).map { pos in
        sqrt(samples[pos..<(pos+320)].reduce(0.0) { $0+Double($1*$1) })
    }
}
let y = try engine.convert(source:speech,reference:voice) { print($0) }
let a = envelope(y), b = envelope(expected)
var xy = 0.0, xx = 0.0, yy = 0.0
for i in a.indices {
    xy += a[i]*b[i]
    xx += a[i]*a[i]
    yy += b[i]*b[i]
}
let score = xy/sqrt(xx*yy)
print("PASS 5s",engine.report,"envelope similarity",score)
precondition(score > 0.85)
let long = try engine.convert(source:speech+speech+speech,reference:voice,full:false) { print($0) }
precondition(long.count == 240000 && long.allSatisfy{$0.isFinite})
print("PASS 15s",engine.report)
