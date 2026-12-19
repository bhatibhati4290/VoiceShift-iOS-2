import Foundation
setbuf(stdout,nil)
let dir = URL(fileURLWithPath: CommandLine.arguments[1],isDirectory:true)
// libsndfile fixtures are mono IEEE float RIFF files with optional metadata.
func raw(_ name:String) throws -> [Float] {
    let data = try Data(contentsOf:dir.appendingPathComponent(name+".wav"))
    print("Reading",name,data.count)
    func word(_ i:Int) -> Int {
        data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset:i,as:UInt32.self)) }
    }
    var i = 12, valid = false
    while i+8 <= data.count {
        let n = word(i+4), start = i+8
        guard start+n <= data.count else { break }
        if word(i) == 0x20746d66 && n >= 16 {
            valid = word(start) == 65539 && word(start+4) == 16000 && word(start+12) == 2097156
        }
        if word(i) == 0x61746164 && valid && n == 320000 {
            return data.withUnsafeBytes { bytes in
                (0..<80000).map { bytes.loadUnaligned(fromByteOffset:start+4*$0,as:Float.self) }
            }
        }
        i = start+n+n%2
    }
    throw RVCError.invalid("Unexpected WAV format or duration: "+name)
}
do {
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

} catch {
    print("SPARC check failed",error)
    exit(1)
}
