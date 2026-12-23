import Foundation
import CryptoKit
import ZIPFoundation

struct Problem: LocalizedError {
    let errorDescription: String?
    init(_ s: String) { errorDescription = s }
}
enum Pack {
    static let fm = FileManager.default
    static let root = URL.applicationSupportDirectory
    static var current: URL? {
        guard let id = UserDefaults.standard.string(forKey:"installed"), UUID(uuidString:id) != nil else { return nil }
        let dir = root.appendingPathComponent(id)
        return fm.fileExists(atPath:dir.appendingPathComponent("manifest.json").path) ? dir : nil
    }
    struct Manifest: Decodable {
        struct Entry: Decodable { let bytes: Int; let sha256: String }
        let package: String
        let format_version: Int
        let files: [String:Entry]
    }
    static func install(_ url: URL) throws {
        let archive = try Archive(url:url,accessMode:.read)
        let id = UUID().uuidString
        var folder = root.appendingPathComponent(id,isDirectory:true)
        try fm.createDirectory(at:folder,withIntermediateDirectories:true)
        var done = false
        defer { if !done { try? fm.removeItem(at:folder) } }
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try folder.setResourceValues(flags)
        try fm.createDirectory(at:folder.appendingPathComponent("Retrieval"),withIntermediateDirectories:true)
        func unpack(_ name:String,_ limit:Int) throws -> URL {
            guard let item = archive[name], item.type == .file, item.uncompressedSize <= UInt64(limit) else { throw Problem("Missing or invalid " + name) }
            let dest = folder.appendingPathComponent(name)
            _ = try archive.extract(item,to:dest)
            return dest
        }
        let manifest = try JSONDecoder().decode(Manifest.self,from:Data(contentsOf:unpack("manifest.json",65536)))
        guard manifest.package == "VoiceShift_iOS_Engine_V1", manifest.format_version == 1 else { throw Problem("Choose the Step 17 engine ZIP.") }
        let sizes = ["Retrieval/centroids.bin":952*768*4,"Retrieval/vectors.bin":37143*768*4,"Retrieval/offsets.bin":953*4,"Retrieval/ids.bin":37143*4,"RMVPE_MelBasis.bin":128*513*4]
        for name in Array(sizes.keys) + ["ContentVec.onnx","RMVPE.onnx","VoiceShift.onnx","settings.json","RMVPE_Preprocessing.json","Retrieval/retrieval.json"] {
            guard let spec = manifest.files[name], spec.bytes > 0, spec.bytes <= (name.hasSuffix(".onnx") ? 420000000 : 120000000), (sizes[name] ?? spec.bytes) == spec.bytes else { throw Problem("Invalid manifest for " + name) }
            let dest = try unpack(name,spec.bytes)
            let file = try FileHandle(forReadingFrom:dest)
            defer { try? file.close() }
            var hash = SHA256()
            var count = 0
            while let block = try file.read(upToCount:1048576), !block.isEmpty {
                hash.update(data:block)
                count += block.count
            }
            guard count == spec.bytes, hash.finalize().map({String(format:"%02x",$0)}).joined() == spec.sha256 else { throw Problem("Checksum mismatch for " + name) }
        }
        let old = current
        UserDefaults.standard.set(id,forKey:"installed")
        done = true
        if let old { try? fm.removeItem(at:old) }
    }
}
