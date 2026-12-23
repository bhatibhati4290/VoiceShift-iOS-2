import AVFoundation
import Foundation

enum Sound {
    static func read(_ url:URL) throws -> [Float] {
        let file = try AVAudioFile(forReading:url)
        let format = file.processingFormat
        guard let target = AVAudioFormat(standardFormatWithSampleRate:16000,channels:1),
              let converter = AVAudioConverter(from:format,to:target),
              let input = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:4096),
              let output = AVAudioPCMBuffer(pcmFormat:target,frameCapacity:240000) else { throw Problem("Unsupported recording format") }
        converter.downmix = true
        var error:NSError?
        var failure:Error?
        let status = converter.convert(to:output,error:&error) { requested,state in
            do {
                try file.read(into:input,frameCount:min(requested,input.frameCapacity))
                if input.frameLength > 0 { state.pointee = .haveData; return input }
            } catch { failure = error }
            state.pointee = .endOfStream
            return nil
        }
        if let failure { throw failure }
        if let error { throw error }
        guard status != .error, output.frameLength >= 8000, let pointer = output.floatChannelData?[0] else { throw Problem("Record at least half a second of speech.") }
        let samples = Array(UnsafeBufferPointer(start:pointer,count:Int(output.frameLength)))
        let peak = samples.reduce(Float(0)) { max($0,abs($1)) }
        guard peak > 0.00001 else { throw Problem("No sound detected") }
        let gain = min(20,0.707946/peak)
        return samples.map { $0*gain }
    }
    static func write(_ samples:[Float],rate:Double,name:String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(name+"-"+String(UUID().uuidString.prefix(6))+".wav")
        let settings:[String:Any] = [AVFormatIDKey:kAudioFormatLinearPCM,AVSampleRateKey:rate,AVNumberOfChannelsKey:1,AVLinearPCMBitDepthKey:24,AVLinearPCMIsFloatKey:false,AVLinearPCMIsBigEndianKey:false]
        let file = try AVAudioFile(forWriting:url,settings:settings)
        guard let buf = AVAudioPCMBuffer(pcmFormat:file.processingFormat,frameCapacity:AVAudioFrameCount(samples.count)), let p = buf.floatChannelData?[0] else { throw Problem("Cannot create WAV") }
        buf.frameLength = buf.frameCapacity
        samples.withUnsafeBufferPointer { p.update(from:$0.baseAddress!,count:samples.count) }
        try file.write(from:buf)
        return url
    }
}
