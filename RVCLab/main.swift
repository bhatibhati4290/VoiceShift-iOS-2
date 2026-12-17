import Foundation
let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let engine = try RVCEngine(dir)
let voices = try String(contentsOf: dir.appendingPathComponent("Voices.txt"),encoding:.utf8).split(separator:"\n").map(String.init)
precondition(voices.count == 8 && Set(voices).count == 8)
let tone = (0..<110250).map { Float(sin(2*Double.pi*150*Double($0)/22050))*0.2 }
let f0 = RVCEngine.pitch(tone)
precondition(abs(f0[100]-150)<2)
let test = RVCEngine.accents([120,120,240,120,120,170,170,0,0],median:120)
precondition(abs(test[2]-120)<0.01 && test[5]>170 && test[7]==0)
let stress = tone.enumerated().map { $0.offset < 55125 ? $0.element * 0.35 : $0.element }
let shaped = RVCEngine.dynamics(stress,tone)
precondition(abs(shaped[1000]) < abs(tone[1000]) && shaped.allSatisfy { $0.isFinite })
try FileManager.default.createDirectory(atPath: "Check", withIntermediateDirectories: true)
func save(_ data: [Float], _ name: String) throws {
    try data.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath:"Check/"+name+".f32")) }
}
for lang in ["English","Hindi","Hinglish"] {
    let source = try VoiceProfile.fromFile(URL(fileURLWithPath:"Fixtures/"+lang+".wav"),phrase:true)
    try save(source, lang+"-source")
    var outputs = [[Float]]()
    for voice in voices {
        let start=Date()
        let y = try engine.convert(source:source,voice:voice,strength:0.45,semitones:0,automatic:true) { _ in }
        precondition(!outputs.contains(y) && y != source)
        try save(y, lang+"-"+voice)
        let previous = try engine.convert(source:source,voice:voice,strength:0.45,semitones:0,automatic:true,expressive:false) { _ in }
        precondition(previous != y && y.allSatisfy { $0.isFinite && abs($0)<1 })
        try save(previous,lang+"-base-"+voice)
        outputs.append(y)
        print("PASS RVC",lang,voice,Date().timeIntervalSince(start),engine.report)
    }
    let z = try engine.convert(source:source,voice:voices.last!,strength:0,semitones:0,automatic:true) { _ in }
    precondition(z != outputs.last!)
    let up = try engine.convert(source:source,voice:voices.last!,strength:0,semitones:3,automatic:true) { _ in }
    precondition(z != up)
    print("PASS pitch and retrieval",lang)
}

