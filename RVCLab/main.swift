import Foundation
let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let engine = try RVCEngine(dir)
let voices = try String(contentsOf: dir.appendingPathComponent("Voices.txt"),encoding:.utf8).split(separator:"\n").map(String.init)
precondition(voices.count == 4)
let tone = (0..<110250).map { Float(sin(2*Double.pi*150*Double($0)/22050))*0.2 }
let f0 = RVCEngine.pitch(tone)
precondition(abs(f0[100]-150)<2)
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
        outputs.append(y)
        print("PASS RVC",lang,voice,Date().timeIntervalSince(start),engine.report)
    }
    let z = try engine.convert(source:source,voice:voices.last!,strength:0,semitones:0,automatic:true) { _ in }
    precondition(z != outputs.last!)
    let up = try engine.convert(source:source,voice:voices.last!,strength:0,semitones:3,automatic:true) { _ in }
    precondition(z != up)
    print("PASS pitch and retrieval",lang)
}

let old = try RVCEngine(URL(fileURLWithPath:"Baseline",isDirectory:true))
let baseline = try VoiceProfile.fromFile(URL(fileURLWithPath:"Fixtures/English.wav"),phrase:true)
for voice in voices {
    let output = try old.convert(source:baseline,voice:voice,strength:0.45,semitones:0,automatic:true) { _ in }
    try save(output,"English-old-"+voice)
}
