import Foundation

/// The Earshot server (server/api in the repo). The PC worker does the real work;
/// the server only holds the queue and hands out download links.
enum API {
    static let base = URL(string: "https://earshot-ashy-six.vercel.app/api/")!

    struct Song: Codable, Identifiable, Equatable {
        let id: String
        let videoId: String
        let url: String
        let parts: [String]
        var title: String?
        var artist: String?
        var status: String          // queued, working, done, failed
        var step: String?
        var error: String?
        var queuedAt: Double
        var doneAt: Double?
        var downloaded: Bool?
        var updatedAt: Double?      // set when a finished lesson's files are refreshed (tools/add_sheet.py)

        var displayTitle: String { title ?? "YouTube \(videoId)" }
    }

    struct SongList: Codable {
        let songs: [Song]
        let workerLastSeen: Double?
    }

    struct FileLink: Codable {
        let name: String
        let size: Int
        let url: URL
    }

    struct FileList: Codable { let files: [FileLink] }

    /// One YouTube video found by the search box.
    struct SearchResult: Codable, Identifiable, Hashable {
        let videoId: String
        let title: String
        let channel: String
        let length: String
        var id: String { videoId }
        var url: String { "https://www.youtube.com/watch?v=\(videoId)" }
        var thumbnail: URL? { URL(string: "https://i.ytimg.com/vi/\(videoId)/mqdefault.jpg") }
    }

    struct SearchResults: Codable { let results: [SearchResult] }

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static var passcode: String { Keychain.read("passcode") ?? "" }

    static func request(_ path: String, method: String = "GET", body: [String: Any]? = nil) async throws -> Data {
        var req = URLRequest(url: URL(string: path, relativeTo: base)!)
        req.httpMethod = method
        req.setValue(passcode, forHTTPHeaderField: "x-app-token")
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "content-type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        req.timeoutInterval = 30
        let (data, response) = try await URLSession.shared.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 401 { throw Failure(message: "The passcode isn't right.") }
        if !(200..<300).contains(code) {
            let text = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["error"] as? String
            throw Failure(message: text ?? "The server answered \(code).")
        }
        return data
    }

    static func songs() async throws -> SongList {
        try JSONDecoder().decode(SongList.self, from: try await request("songs"))
    }

    /// `sheet`: a link to the song's original sheet music (a PDF, or a video
    /// that shows it) for the piano Song Guide.
    static func add(url: String, parts: [String], sheet: String = "") async throws -> Song {
        var body: [String: Any] = ["url": url, "parts": parts]
        if !sheet.isEmpty { body["sheet"] = sheet }
        return try JSONDecoder().decode(Song.self, from: try await request("songs", method: "POST", body: body))
    }

    static func search(_ words: String) async throws -> [SearchResult] {
        var q = URLComponents()
        q.queryItems = [URLQueryItem(name: "q", value: words)]
        return try JSONDecoder().decode(SearchResults.self,
                                        from: try await request("search?" + (q.percentEncodedQuery ?? "").replacingOccurrences(of: "+", with: "%2B"))).results
    }

    static func files(_ id: String) async throws -> [FileLink] {
        try JSONDecoder().decode(FileList.self, from: try await request("songs?files=\(id)")).files
    }

    static func markDownloaded(_ id: String) async throws {
        _ = try await request("songs", method: "POST", body: ["downloaded": id])
    }

    static func retry(_ id: String) async throws {
        _ = try await request("songs", method: "POST", body: ["retry": id])
    }

    static func remove(_ id: String) async throws {
        _ = try await request("songs", method: "POST", body: ["remove": id])
    }

    static func register(device token: String) async throws {
        _ = try await request("device", method: "POST", body: ["token": token])
    }

    /// Accepts youtube.com, youtu.be, music.youtube.com, shorts and live links.
    static func looksLikeYouTube(_ text: String) -> Bool {
        guard let url = URL(string: text.trimmingCharacters(in: .whitespacesAndNewlines)),
              let host = url.host?.lowercased() else { return false }
        return host.hasSuffix("youtube.com") || host == "youtu.be"
    }
}
