import Foundation

// 16 kHz, 20 ms sine windows with 50% overlap. Each output hop is
// delayed one hop. Exchange smooth spectral envelopes without summing
// two pitched waveforms. Preserve original attacks and noisy consonants.
struct Hybrid {
    private static let window=(0..<320).map { Float(sin((Double($0)+0.5)*Double.pi/320)) }
    private static let cosine=(0..<256).map { Float(cos(Double($0)*Double.pi/256)) }
    private static let sine=(0..<256).map { Float(sin(Double($0)*Double.pi/256)) }
    private struct Spectrum {
        var r=[Float](repeating:0,count:512)
        var j=[Float](repeating:0,count:512)
        init(_ x:[Float]) {
            for i in x.indices {r[i]=x[i]*Hybrid.window[i]}
            fft(false)
        }
        mutating func fft(_ inverse:Bool) {
            var b=0
            for i in 1..<512 {
                var bit=256
                while b & bit != 0 {b ^= bit; bit >>= 1}
                b ^= bit
                if i<b {r.swapAt(i,b);j.swapAt(i,b)}
            }
            var h=1
            while h<512 {
                for k in 0..<h {
                    let m=k*(256/h)
                    let c=Hybrid.cosine[m],s=inverse ? Hybrid.sine[m] : -Hybrid.sine[m]
                    for a in stride(from:k,to:512,by:2*h) {
                        let d=a+h
                        let u=c*r[d]-s*j[d],v=s*r[d]+c*j[d]
                        r[d]=r[a]-u;j[d]=j[a]-v
                        r[a]+=u;j[a]+=v
                    }
                }
                h*=2
            }
        }
        func envelope()->[Float] {
            var e=[Float](repeating:0,count:257)
            for i in e.indices {e[i]=r[i]*r[i]+j[i]*j[i]}
            // Two box filters approximate triangular smoothing around each bin.
            for _ in 0..<2 {
                var v:Float=0
                let old=e
                for i in -6...262 {
                    if i>=0 && i<257 {v+=old[i]}
                    if i>=13 {v-=old[i-13]}
                    if i>=6 {e[i-6]=max(0,v)/13}
                }
            }
            return e
        }
    }
    private var prevX=[Float](repeating:0,count:160)
    private var prevY=[Float](repeating:0,count:160)
    private var tail=[Float](repeating:0,count:160)
    private var protection:Float=0
    private var gains=[Float](repeating:1,count:257)
    mutating func render(_ input:[Float],_ voice:[Float],clarity:Bool)->[Float] {
        precondition(input.count==voice.count && input.count%160==0)
        var out=[Float]()
        out.reserveCapacity(input.count)
        for n in stride(from:0,to:input.count,by:160) {
            let x=prevX+Array(input[n..<n+160]),y=prevY+Array(voice[n..<n+160])
            let old=VoiceGain.level(prevX)
            prevX=Array(input[n..<n+160]);prevY=Array(voice[n..<n+160])
            let a=VoiceGain.level(x),b=VoiceGain.level(y)
            let src=Spectrum(x),gen=Spectrum(y)
            let p=src.envelope(),q=gen.envelope()
            let total=p.reduce(0,+)
            let high=p[62...].reduce(0,+)/max(total,0.000001)
            let onset=VoiceGain.level(prevX)>max(0.006,old*2.2)
            let need:Float = onset || (a>0.005 && b<a*0.19) ? 1 : min(1,max(0,(high-0.12)*3))
            protection=max(need,protection*0.48)
            let ratio=max(0.35,min(3,max(b,0.001)/max(a,0.001)))
            let floorP=max(0.00001,total*0.00008)
            let floorQ=max(0.00001,q.reduce(0,+)*0.00008)
            var z=gen
            for k in 0...256 {
                let eq=sqrt((p[k]+floorP)/(q[k]+floorQ))*ratio
                let target=max(0.38,min(2.65,eq))
                gains[k]+=0.65*(target-gains[k])
                let band=min(1,max(0,(Float(k)-25)/55))
                let weight:Float=clarity ? 1 : protection*(0.35+0.65*band)
                let wet=(1-weight)*(1+(gains[k]-1)*(0.38+0.4*band))
                let color:Float=clarity ? (1-protection)*0.76 : 0
                let dry=weight*(1+color*(1/gains[k]-1))
                z.r[k]=wet*gen.r[k]+dry*src.r[k]
                z.j[k]=wet*gen.j[k]+dry*src.j[k]
                if k>0 && k<256 {z.r[512-k]=z.r[k];z.j[512-k] = -z.j[k]}
            }
            z.fft(true)
            for i in 0..<160 {
                let sample=tail[i]+z.r[i]*Self.window[i]/512
                out.append(max(-0.96,min(0.96,sample)))
                tail[i]=z.r[i+160]*Self.window[i+160]/512
            }
        }
        return out
    }
    static func offline(_ x:[Float],_ y:[Float],clarity:Bool)->[Float] {
        var processor=Hybrid()
        let pad=[Float](repeating:0,count:160)
        return Array(processor.render(x+pad,y+pad,clarity:clarity).dropFirst(160))
    }
}
