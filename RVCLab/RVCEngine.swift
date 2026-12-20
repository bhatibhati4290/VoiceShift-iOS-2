import Foundation
struct XError: LocalizedError {
    let reason:String
    init(_ reason:String) { self.reason=reason }
    var errorDescription:String? { reason }
}

final class RVCEngine {
    static let names=["speaker_encoder","semantic_tokenizer","sac_encoder","converter","sac_decoder","flashsr"]
    let dir:URL
    let filters:[Float]
    var report=""
    init(_ dir:URL) throws {
        self.dir=dir
        #if os(iOS)
        let root=Bundle.main.bundleURL
        #else
        let root=dir
        #endif
        let data=try Data(contentsOf:root.appendingPathComponent("filters.bin"))
        guard data.count==1134992*4 else { throw XError("Invalid X-VC filters") }
        filters=data.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) }
    }
    func spec(_ op:Int32,_ x:[Float])->[Float]{
        let count=op==0 ? ((x.count-400)/160+1)*80 : (op==1 ? (x.count/320+1)*128 : x.count/160*128)
        var output=[Float](repeating:0,count:count)
        _=features(op,x,Int32(x.count),filters,&output)
        return output
    }
    var coreRequested = false
    private var fallback = [String]()
    private var cachedRef = [Float]()
    private var cachedBlend = false
    private var cachedCond = [Float]()
    private var cachedEmb = [Float]()
    private var lastWave = [Float]()
    private var lastEnhanced = [Float]()
    private var timings = [String]()
    var enhancementReport = ""
    var referenceHit = false
    func batch(_ op:Int,_ rows:[[Float]],_ count:Int,_ progress:(String)->Void)throws->[[Float]] {
        if coreRequested && (op == 2 || op == 4) {
            do { return try execute(op,rows,count,1,progress) }
            catch {
                try Task.checkCancellation()
                fallback.append((op == 2 ? "Encoder" : "Decoder") + ": " + String(error.localizedDescription.prefix(155)))
            }
        }
        return try execute(op,rows,count,0,progress)
    }
    func execute(_ op:Int,_ rows:[[Float]],_ count:Int,_ core:Int32,_ progress:(String)->Void)throws->[[Float]] {
        try Task.checkCancellation()
        let label=["Reference","Words","Audio","Voice","Synthesis","FlashSR"][op]
        let begin = ProcessInfo.processInfo.systemUptime
        progress(label+" · loading")
        let path=dir.appendingPathComponent(Self.names[op]+".onnx").path
        guard let ptr=seed_open(path,core) else {throw XError(label+": "+String(cString:seed_error()))}
        let loaded = ProcessInfo.processInfo.systemUptime
        defer {
            seed_close(ptr)
            if op != 5 {
                timings.append(String(format:"%@ %.2f + %.2f s",label,loaded-begin,ProcessInfo.processInfo.systemUptime-loaded))
            }
        }
        var out=[[Float]]()
        for (i,row) in rows.enumerated() {
            try Task.checkCancellation()
            progress("\(label) · \(i+1)/\(rows.count)")
            var v=[Float](repeating:0,count:count)
            guard seed_run(ptr,Int32(op),row,Int64(row.count),&v,Int32(count))==Int32(count) else {throw XError(label+": "+String(cString:seed_error()))}
            guard v.allSatisfy({$0.isFinite}) else {throw XError("Invalid "+label)}
            out.append(v)
        }
        return out
    }
    func enhance(_ x:[Float]) throws -> [Float] {
        guard !x.isEmpty, x.count % 16000 == 0 else { throw XError("Unexpected input duration") }
        if x == lastWave {
            enhancementReport = "FlashSR · cached"
            return lastEnhanced
        }
        let start = ProcessInfo.processInfo.systemUptime
        let pad = [Float](repeating:0,count:1600)
        let padded = pad+x+pad
        let rows = stride(from:0,to:x.count,by:16000).map { Array(padded[$0..<($0+19200)]) }
        let result = try batch(5,rows,57600,{_ in})
        // Preserve X-VC speech through band-limited interpolation. Only use
        // FlashSR above the original band, with a local energy ceiling.
        func lowpass(_ hz: Double) -> [Float] {
            var taps = [Double]()
            for k in -48...48 {
                let p = Double.pi*Double(k)
                let a = k == 0 ? hz/24000 : sin(p*hz/24000)/p
                taps.append(a*(0.42+0.5*cos(p/48)+0.08*cos(p/24)))
            }
            let total = taps.reduce(0,+)
            return taps.map{Float($0/total)}
        }
        let interp = lowpass(8000)
        let reject = lowpass(8800)
        var y = [Float]()
        var speech:Float = 0, detail:Float = 0, mix:Float = 0
        for (j,row) in result.enumerated() {
            try Task.checkCancellation()
            let origin = j*16000+1600
            for t in 0..<48000 {
                let i = t+4800
                var base:Float = 0, low:Float = 0
                for k in stride(from:t%3,to:97,by:3) {
                    base += padded[origin+(t+48-k)/3]*interp[k]
                }
                base *= 3
                for k in 0..<97 { low += row[i+48-k]*reject[k] }
                let high = row[i]-low
                speech += 0.002*(base*base-speech)
                detail += 0.002*(high*high-detail)
                let cap = min(Float(0.85),0.20*sqrt(max(0,speech)/(max(0,detail)+1e-9)))
                mix += 0.005*(cap-mix)
                y.append(base+high*mix)
            }
        }
        let e = y.reduce(Float.zero){$0+$1*$1}
        let peak = y.reduce(Float.zero){max($0,abs($1))}
        guard e.isFinite, e > 0.000001 else { throw XError("Invalid neural output") }
        let gain = min(0.95/peak,sqrt(3*x.reduce(Float.zero){$0+$1*$1}/e))
        lastWave = x
        lastEnhanced = y.map{$0*gain}
        enhancementReport = String(format:"FlashSR · %.2f s", ProcessInfo.processInfo.systemUptime-start)
        return lastEnhanced
    }
    func clean(_ x:[Float])->[Float] {
        var a=0.0,b=0.0
        let k=tan(Double.pi*40/16000), norm=1/(1+sqrt(2.0)*k+k*k)
        let c=2*(k*k-1)*norm, d=(1-sqrt(2.0)*k+k*k)*norm
        let y=x.map { v -> Float in
            let t=Double(v)*norm, s=t+a
            a=b-2*t-c*s
            b=t-d*s
            return Float(s)
        }
        let gain=0.85/max(0.001,y.reduce(Float.zero){max($0,abs($1))})
        return y.map{$0*gain}
    }
    func convert(source:[Float],reference:[Float],full:Bool=true,prepared:Bool=false,longer:Bool=false,blend:Bool=false,core:Bool=false,progress:(String)->Void)throws->[Float]{
        guard [80000,240000].contains(source.count),reference.count>=80000 else {throw XError("Invalid clip length")}
        coreRequested = core
        fallback = []
        timings = []
        lastWave = []
        lastEnhanced = []
        let clock=ProcessInfo.processInfo
        let t=clock.systemUptime
        let voice=Array(reference.prefix(128000))
        let ref=prepared ? voice : clean(voice)
        referenceHit = cachedRef == ref && cachedBlend == blend
        var cond = cachedCond
        var emb = cachedEmb
        if !referenceHit {
        cond=spec(1,ref)
        var rows = [spec(0,ref)]
        if blend && ref.count == 128000 {
            rows += [spec(0,Array(ref.prefix(80000))),spec(0,Array(ref.suffix(80000)))]
        }
        let vectors = try batch(0,rows,192,progress)
        emb = vectors[0]
        if vectors.count == 3 {
            let magnitude = sqrt(emb.reduce(Float.zero){$0+$1*$1})
            for i in emb.indices { emb[i] = emb[i]*0.5 + (vectors[1][i]+vectors[2][i])*0.25 }
            let scale = magnitude / max(1e-8,sqrt(emb.reduce(Float.zero){$0+$1*$1}))
            emb = emb.map{$0*scale}
        }
        cachedRef = ref
        cachedBlend = blend
        cachedCond = cond
        cachedEmb = emb
        }
        let step = longer ? 30720 : 25600
        let left = 34560-step
        let pad=[Float](repeating:0,count:left)+(prepared ? source : clean(source))+[Float](repeating:0,count:38400)
        let windows=stride(from:0,to:source.count,by:step).map { Array(pad[$0..<$0+38400]) }
        let t1=clock.systemUptime
        let ids=try batch(1,windows.map{spec(2,$0)},30,progress)
        let t2=clock.systemUptime
        let z=try batch(2,windows,122880,progress)
        var args=[[Float]]()
        for i in z.indices {args.append(ids[i]+z[i]+cond+emb)}
        let values=try batch(3,args,122880,progress)
        let waves=try batch(4,values,38400,progress)
        var y=[Float]()
        for (i,w) in waves.enumerated(){
            if i>0 && full {
                let pos=y.count-320
                for j in 0..<320 {
                    let weight=Float(j)/320
                    y[pos+j]=y[pos+j]*(1-weight)+w[left-320+j]*weight
                }
            }
            y.append(contentsOf:w[left..<34560])
        }
        y.removeLast(y.count-source.count)
        let peak=y.reduce(Float.zero){max($0,abs($1))}
        guard peak>0.0001, y != source else { throw XError("Conversion produced no usable audio") }
        let end=clock.systemUptime
        report=String(format:"X-VC · %.2f s total\nReference %.2f s · Tokens %.2f s · Audio %.2f s",end-t,t1-t,t2-t1,end-t2)
        report += referenceHit ? "\nReference cached" : "\nReference computed"
        report += String(format:" · %.2f× duration", (end-t)*16000/Double(source.count))
        if core { report += fallback.isEmpty ? "\nCore ML requested for codec" : "\nCPU fallback · " + fallback.joined(separator:"\n") }
        report += "\nLoad + run\n" + timings.joined(separator:"\n")
        return prepared ? y : y.map{$0*min(60,0.85/peak)}
    }
}
