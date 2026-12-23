import Foundation
import Accelerate

enum DSP {
    static func prepare(_ raw:[Float]) throws -> [Float] {
        guard raw.count >= 8000, raw.allSatisfy({$0.isFinite}), let peak = raw.map({abs($0)}).max(), peak > 0.00001 else { throw Problem("Use at least half a second of audible speech.") }
        var x = raw.map { Double($0 * min(1,0.95/peak)) }
        // Odd edge extension and forward/backward fifth-order Butterworth at 48 Hz.
        let left = (1...18).reversed().map { 2*x[0]-x[$0] }
        let right = (1...18).map { 2*x[x.count-1]-x[x.count-1-$0] }
        x = left + x + right
        let k = tan(Double.pi*48/16000)
        for _ in 0..<2 {
            var prev = x[0], out = 0.0
            for i in x.indices {
                let v = x[i]
                out = (v-prev+(1-k)*out)/(1+k)
                x[i] = out
                prev = v
            }
            for q in [0.61803398875,1.61803398875] {
                let b = 1/(1+k/q+k*k)
                let a1 = 2*(k*k-1)*b, a2 = (1-k/q+k*k)*b
                var p = x[0], pp = p, y = 0.0, yy = 0.0
                for i in x.indices {
                    let v = x[i]
                    let z = b*(v-2*p+pp)-a1*y-a2*yy
                    pp=p; p=v; yy=y; y=z; x[i]=z
                }
            }
            x.reverse()
        }
        let s = x.dropFirst(18).dropLast(18).map { Float($0) }
        func reflect(_ i:Int) -> Float {
            let m = abs(i) % (2*s.count-2)
            return s[min(m,2*s.count-2-m)]
        }
        return (-16000..<(s.count+16000)).map(reflect)
    }

    static func mel(_ x:[Float],_ basis:[Float]) throws -> ([Float],Int) {
        let n = x.count/160+1, padded = ((n+31)/32)*32
        guard let setup = vDSP_create_fftsetup(10,FFTRadix(kFFTRadix2)) else { throw Problem("FFT unavailable") }
        defer { vDSP_destroy_fftsetup(setup) }
        let window = (0..<1024).map { Float(0.5-0.5*cos(2*Double.pi*Double($0)/1024)) }
        var re = [Float](repeating:0,count:1024), im = re
        var mag = [Float](repeating:0,count:513)
        var bands = [Float](repeating:0,count:128)
        var result = [Float](repeating:0,count:128*padded)
        for t in 0..<n {
            for j in 0..<1024 {
                let i = abs(t*160+j-512)
                re[j] = x[min(i,2*x.count-2-i)]*window[j]
                im[j] = 0
            }
            re.withUnsafeMutableBufferPointer { r in
                im.withUnsafeMutableBufferPointer { i in
                    var c = DSPSplitComplex(realp:r.baseAddress!,imagp:i.baseAddress!)
                    vDSP_fft_zip(setup,&c,1,10,FFTDirection(FFT_FORWARD))
                    vDSP_zvabs(&c,1,&mag,1,513)
                }
            }
            vDSP_mmul(basis,1,mag,1,&bands,1,128,1,513)
            for j in 0..<128 { result[j*padded+t] = log(max(bands[j],1e-5)) }
        }
        for j in 0..<128 {
            for t in n..<padded { result[j*padded+t] = result[j*padded+2*n-2-t] }
        }
        return (result,padded)
    }

    static func pitch(_ scores:[Float],_ frames:Int,_ shift:Int) -> ([Int64],[Float]) {
        var coarse = [Int64](), hz = [Float]()
        for t in 0..<frames {
            let start = t*360
            var peak = 0
            for i in 1..<360 where scores[start+i] > scores[start+peak] { peak=i }
            var f = 0.0
            if scores[start+peak] > 0.03 {
                var sum = 0.0, weight = 0.0
                for i in max(0,peak-4)...min(359,peak+4) {
                    let w = Double(scores[start+i])
                    sum += w*(20*Double(i)+1997.3794084376191)
                    weight += w
                }
                f = 10*exp2(sum/weight/1200+Double(shift)/12)
            }
            hz.append(Float(f))
            let m = log((700+f)/750)*254/log(1800.0/750)+1
            coarse.append(Int64(min(255,max(1,m.rounded()))))
        }
        return (coarse,hz)
    }
}
