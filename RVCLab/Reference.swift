import Foundation
import AVFoundation


enum ProfileFailure: LocalizedError {
    case tooShort, weak, invalid, missing
    var errorDescription: String? {
        switch self {
        case .tooShort: return "Use at least 10 seconds of one person speaking."
        case .weak: return "Too little clear speech. Try 15–30 seconds without long pauses, loud noise or clipping."
        case .invalid: return "Could not read this sample. Try a WAV or M4A file."
        case .missing: return "Voice profile encoder missing from this build."
        }
    }
}

enum VoiceProfile {
    static let rate = 16000
    static let size = 5 * rate
    static let padded = 431 * 256

    static func fromFile(_ url: URL, phrase: Bool = false, seconds: Int = 5) throws -> [Float] {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let input = file.processingFormat
        let hz = input.sampleRate
        guard hz >= 8000, hz <= 192000, input.channelCount > 0, input.channelCount <= 8 else { throw ProfileFailure.invalid }
        guard phrase || Double(file.length) >= hz * 10 else { throw ProfileFailure.tooShort }
        // Read exactly the available frames. Some decoders report a read past EOF as an error.
        guard let mono = AVAudioFormat(standardFormatWithSampleRate: hz, channels: 1),
              let source = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: 8192),
              let mixed = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: UInt32(min(file.length,Int64(30*hz)))),
              let target = mixed.floatChannelData?[0] else { throw ProfileFailure.invalid }
        var used = 0
        while used < Int(mixed.frameCapacity) {
            let count = min(Int(source.frameCapacity), Int(mixed.frameCapacity)-used)
            try file.read(into: source, frameCount: UInt32(count))
            let n = Int(source.frameLength)
            if n == 0 { break }
            guard let channels = source.floatChannelData else { throw ProfileFailure.invalid }
            for i in 0..<n {
                var sum: Float = 0
                for c in 0..<Int(input.channelCount) { sum += channels[c][i] }
                target[used+i] = sum / Float(input.channelCount)
            }
            used += n
        }
        mixed.frameLength = UInt32(used)
        guard used > 0 else { throw ProfileFailure.invalid }
        var values: [Float]
        if hz == Double(rate) {
            values = Array(UnsafeBufferPointer(start:target, count:used))
        } else {
            guard let output = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1),
                  let converter = AVAudioConverter(from: mono, to: output),
                  let dest = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: UInt32(30 * rate + 1024))
            else { throw ProfileFailure.invalid }
            var sent = false
            var err: NSError?
            let status = converter.convert(to: dest, error: &err) { _, flag in
                if sent { flag.pointee = .endOfStream; return nil }
                sent = true
                flag.pointee = .haveData
                return mixed
            }
            if let err { throw err }
            guard status != .error, let data = dest.floatChannelData?[0] else { throw ProfileFailure.invalid }
            values = Array(UnsafeBufferPointer(start:data, count:min(Int(dest.frameLength),30*rate)))
        }
        if phrase {
            let n = seconds == 15 && values.count > size + 512 ? 3*size : size
            var first = Array(values.prefix(n))
            first += Array(repeating: 0, count: n - first.count)
            return try phraseSamples(first)
        }
        // Account for fractional resampler delay only after checking source duration.
        if values.count >= 2 * size - 512 && values.count < 2 * size {
            values += Array(repeating: 0, count: 2 * size - values.count)
        }
        guard values.count >= 2*size else { throw ProfileFailure.tooShort }
        _ = try select(values)
        return values
    }

    static func referenceBlocks(_ samples: [Float], choice:Int = 0) throws -> [Float] {
        if choice != 0 {
            let start = choice == 1 ? 0 : samples.count-size
            return try select(Array(samples[start..<(start+size)]))
        }
        let first = try select(samples)
        // Prefer contiguous speech. Reject clipping before normalization.
        var best = first
        var high = -Float.infinity
        for n in [size] {
            guard samples.count >= n else { continue }
            for start in stride(from:0, through:samples.count-n, by:4000) {
                let x = Array(samples[start..<(start+n)])
                guard x.allSatisfy({$0.isFinite}), x.lazy.filter({abs($0)>0.995}).prefix(10).count < 10 else { continue }
                let rms = Levels.blocks(x)
                let sorted = rms.sorted()
                let loud = sorted[sorted.count*9/10]
                guard loud > 0.003 else { continue }
                let floor = sorted[sorted.count/10]
                let threshold = max(0.002, loud*0.10, floor*1.6)
                let active = rms.filter { $0 > threshold }.count
                let fraction = Float(active)/Float(rms.count)
                guard fraction >= 0.4 else { continue }
                let score = fraction - 0.45*floor/loud - 0.1*(rms.first!+rms.last!)/loud
                if score > high {
                    high = score
                    let peak = x.reduce(Float.zero){max($0,abs($1))}
                    best = x.map { $0*min(6,0.75/peak) }
                }
            }
            if high.isFinite { break }
        }
        return best
    }

    static func phraseSamples(_ samples: [Float]) throws -> [Float] {
        if samples.count == size { guard samples.allSatisfy({$0.isFinite}), samples.contains(where:{abs($0)>0.0001}) else {throw ProfileFailure.weak}; return samples }
        guard samples.count == 3*size, samples.allSatisfy({ $0.isFinite }) else { throw ProfileFailure.invalid }
        _ = try select(samples)
        let peak = samples.reduce(Float.zero) { max($0,abs($1)) }
        let gain = min(6,0.75/max(0.001,peak))
        return samples.map { $0*gain }
    }

    static func select(_ values: [Float]) throws -> [Float] {
        guard values.count >= size else { throw ProfileFailure.tooShort }
        var best = [Float]()
        var score = 0
        for start in stride(from: 0, through: values.count - size, by: size / 2) {
            let chunk = Array(values[start..<(start+size)])
            guard chunk.allSatisfy({ $0.isFinite }), chunk.lazy.filter({ abs($0) > 0.995 }).prefix(50).count < 50 else { continue }
            let peak = chunk.reduce(Float.zero) { max($0,abs($1)) }
            let threshold = max(0.002,peak*0.025)
            let occupied = stride(from: 0, to: size, by: 320).filter { i in
                chunk[i..<(i+320)].reduce(Float.zero) { $0+$1*$1 } > threshold * threshold * 320
            }.count
            if occupied > score {
                score = occupied
                let gain = min(6,0.75/max(0.001,peak))
                best = chunk.map { $0*gain }
            }
        }
        guard score >= 75 else { throw ProfileFailure.weak }
        return best
    }
}

enum Levels {
    static func blocks(_ x: [Float]) -> [Float] {
        stride(from: 0, to: x.count, by: 320).map { i in
            let end = min(x.count,i+320)
            let e = x[i..<end].reduce(Float.zero) { $0 + $1*$1 }
            return sqrt(e / Float(end-i))
        }
    }
    static func lift(_ x: [Float]) -> [Float] {
        let rms = blocks(x)
        let typical = rms.sorted()[rms.count*9/10]
        var gain = [Float]()
        for i in rms.indices {
            let peak = rms[max(0,i-3)...min(i+3,rms.count-1)].max() ?? 0
            let factor = min(2,sqrt(typical / max(peak,0.0001)))
            gain.append(peak < typical*0.04 ? 1 : max(1,factor))
        }
        var smooth: Float = 1
        var y = x
        for i in x.indices {
            smooth += (gain[i/320]-smooth)*0.001
            y[i] *= smooth
        }
        let trim = min(1,0.90 / max(0.001,y.reduce(Float.zero) { max($0,abs($1)) }))
        return y.map { $0*trim }
    }
    static func check(_ x: [Float], _ y: [Float]) -> String {
        let a = blocks(x), b = blocks(y)
        let high = a.sorted()[a.count*9/10]
        let low = b.sorted()[b.count*9/10]
        var run = 0
        for i in 0..<min(a.count,b.count) {
            let near = b[max(0,i-2)...min(b.count-1,i+2)].max() ?? 0
            run = a[i] > high*0.10 && near < low*0.04 ? run+1 : 0
            if run >= 4 { return String(format: "Possible output dip near %.2f s", Double(i-3)*0.02) }
        }
        return "No sustained output dip detected"
    }
}


struct VoiceGain {
    private(set) var gain:Float = 1
    private var started=false
    static func level(_ x:[Float])->Float {
        sqrt(x.reduce(Float.zero){$0+$1*$1}/Float(max(1,x.count)))
    }
    static func db(_ rms:Float)->Double {20*log10(Double(max(0.00001,rms)))}
    mutating func process(_ x:[Float])->[Float] {
        let rms=Self.level(x)
        let peak=x.reduce(Float.zero){max($0,abs($1))}
        let active=rms>0.00065 && peak>0.002
        let target:Float = active ? min(24,max(0.4,0.075/rms)) : min(1,gain)
        if active && !started {gain=target;started=true}
        var y=x
        let speed:Float = target<gain ? 0.003 : 0.00065
        for i in x.indices {
            gain += (target-gain)*speed
            let z=x[i]*gain, a=abs(z)
            if a>0.48 {
                let d=a-0.48
                y[i]=(z<0 ? -1:1)*(0.48+0.46*d/(0.46+d))
            } else {y[i]=z}
        }
        return y
    }
    static func adjusted(_ x:[Float])->[Float] {
        var state=VoiceGain(),out=[Float]()
        for i in stride(from:0,to:x.count,by:1600) {
            out += state.process(Array(x[i..<min(i+1600,x.count)]))
        }
        return out
    }
    static func report(_ x:[Float],_ y:[Float])->String {
        let a=Levels.blocks(x),b=Levels.blocks(y)
        guard !a.isEmpty,a.count==b.count else {return "Check clip lengths"}
        let floor=max(0.00065,(a.max() ?? 0)*0.055)
        var run=0,loss=0,speech=0
        for i in a.indices {
            let active=a[i]>floor
            if active {speech+=1}
            let near = b[max(0,i-2)...min(i+2,b.count-1)].max() ?? 0
            run = active && near<0.0015 ? run+1 : 0
            if run==4 {loss+=1}
        }
        let info=speech<5 ? "Input too quiet" : "Possible dips ≥80 ms: \(loss)"
        return String(format:"%.0f dBFS · ",db(level(y)))+info
    }
}

struct SteadyInput {
    private var prev:Float=0, hp:Float=0, envelope:Float=0
    private(set) var gain:Float=1
    mutating func apply(_ x:[Float])->[Float] {
        var y=x
        for i in x.indices {
            hp=0.966*(hp+x[i]-prev)
            prev=x[i]
            y[i]=hp
        }
        let rms=VoiceGain.level(y)
        if rms>0.001 {
            envelope=max(rms,0.91*envelope)
        }
        let target:Float = envelope>0 ? min(20,max(0.35,0.085/envelope)) : 1
        let rate:Float=target<gain ? 0.004 : 0.00055
        for i in y.indices {
            gain += rate*(target-gain)
            let z=y[i]*gain
            y[i]=0.93*tanh(z/0.93)
        }
        return y
    }
    static func full(_ x:[Float])->[Float] {
        var s=SteadyInput(),y=[Float]()
        for i in stride(from:0,to:x.count,by:1600) {
            y+=s.apply(Array(x[i..<min(i+1600,x.count)]))
        }
        return y
    }
    static func summary(_ x:[Float])->String {
        let rms=Levels.blocks(x).sorted()
        guard !rms.isEmpty else {return ""}
        var last:Float=0, diff:Float=0
        for v in x {diff+=(v-last)*(v-last);last=v}
        let bright=sqrt(diff/Float(x.count))/max(0.000001,VoiceGain.level(x))
        return String(format:"Quiet / loud frames %.0f / %.0f dBFS · brightness %.2f",VoiceGain.db(rms[rms.count/10]),VoiceGain.db(rms[rms.count*9/10]),bright)
    }
}

// A short high-pass FIR at 3.6 kHz. Gate by local high-band energy.
// The one-sided filter adds no lookahead to the playback scheduler.
struct Consonants {
    static let taps:[Float] = (0...30).map { i in
        let n=Double(i-15)
        let lp=n==0 ? 0.45 : sin(Double.pi*0.45*n)/(Double.pi*n)
        let win=0.54-0.46*cos(Double.pi*Double(i)/30)
        return Float((n==0 ? 1.0 : 0.0)-lp*win)
    }
    private var past=[Float](repeating:0,count:30)
    private var amount:Float=0
    mutating func add(_ x:[Float],to voice:[Float])->[Float] {
        precondition(x.count==voice.count)
        let data=past+x
        past=Array(data.suffix(30))
        var out=voice,high=x
        for i in x.indices {
            var sum:Float=0
            for j in 0...30 {sum+=data[i+j]*Self.taps[j]}
            high[i]=sum
        }
        for i in stride(from:0,to:x.count,by:160) {
            let r=i..<min(i+160,x.count)
            let a=VoiceGain.level(Array(x[r])),h=VoiceGain.level(Array(high[r]))
            let desired:Float = h>0.004 ? 0.24*min(1,max(0,(h/max(a,0.001)-0.20)*3)) : 0
            for k in r {
                amount+=0.035*(desired-amount)
                out[k]=max(-0.97,min(0.97,voice[k]+amount*high[k]))
            }
        }
        return out
    }
}
