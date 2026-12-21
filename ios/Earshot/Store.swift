import Foundation
import SwiftUI

/// The song list, kept in step with the server, plus the lessons saved on the phone.
@MainActor
final class Store: ObservableObject {
    static let shared = Store()

    @Published var songs: [API.Song] = []
    @Published var workerLastSeen: Date?
    @Published var message: String?
    @Published var downloading: Set<String> = []
    @Published var openSong: String?          // set when a notification is tapped

    private var pollTask: Task<Void, Never>?

    /// Lessons live in Application Support/Lessons/<song id>/
    static var lessonsFolder: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("Lessons", isDirectory: true)
    }

    static func folder(for id: String) -> URL {
        lessonsFolder.appendingPathComponent(id, isDirectory: true)
    }

    static func savedFiles(for id: String) -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: folder(for: id).path))?.sorted() ?? []
    }

    /// The cloud has newer files than the ones saved on this phone.
    func isOutdated(_ song: API.Song) -> Bool {
        guard let updated = song.updatedAt else { return false }
        let saved = try? String(contentsOf: Store.folder(for: song.id).appendingPathComponent(Store.versionFile), encoding: .utf8)
        return saved != String(updated)
    }

    static let versionFile = "updated.txt"

    func isSaved(_ song: API.Song) -> Bool {
        song.parts.allSatisfy { part in
            FileManager.default.fileExists(atPath: Store.folder(for: song.id).appendingPathComponent("\(part).html").path)
        }
    }

    /// Saved songs stay listed even after the server forgets them.
    private var savedSongsFile: URL { Store.lessonsFolder.appendingPathComponent("songs.json") }

    init() {
        try? FileManager.default.createDirectory(at: Store.lessonsFolder, withIntermediateDirectories: true)
        if let data = try? Data(contentsOf: savedSongsFile),
           let saved = try? JSONDecoder().decode([API.Song].self, from: data) {
            songs = saved
        }
    }

    private func remember() {
        if let data = try? JSONEncoder().encode(songs) { try? data.write(to: savedSongsFile) }
    }

    func refresh() async {
        guard !API.passcode.isEmpty else { return }
        do {
            let list = try await API.songs()
            let fromServer = Set(list.songs.map(\.id))
            // keep songs saved on the phone that the server no longer lists
            let kept = songs.filter { !fromServer.contains($0.id) && isSaved($0) }
            songs = (list.songs + kept).sorted { $0.queuedAt > $1.queuedAt }
            workerLastSeen = list.workerLastSeen.map { Date(timeIntervalSince1970: $0 / 1000) }
            message = nil
            remember()
            for song in songs where song.status == "done" && !isSaved(song) && song.downloaded != true {
                await download(song)
            }
            // a lesson refreshed on the PC (say, a guide that gained its original
            // sheet music) replaces the copy saved here
            for song in songs where song.status == "done" && isSaved(song) && isOutdated(song) {
                await download(song)
            }
        } catch {
            message = error.localizedDescription
        }
    }

    /// Checks every few seconds while something is still being made.
    func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refresh()
                let busy = self?.songs.contains { $0.status == "queued" || $0.status == "working" } ?? false
                try? await Task.sleep(for: .seconds(busy ? 10 : 60))
            }
        }
    }

    func stopPolling() { pollTask?.cancel() }

    func add(url: String, parts: [String], sheet: String = "") async -> Bool {
        do {
            let song = try await API.add(url: url, parts: parts, sheet: sheet)
            songs.insert(song, at: 0)
            remember()
            startPolling()
            return true
        } catch {
            message = error.localizedDescription
            return false
        }
    }

    func download(_ song: API.Song) async {
        guard !downloading.contains(song.id) else { return }
        downloading.insert(song.id)
        defer { downloading.remove(song.id) }
        do {
            let folder = Store.folder(for: song.id)
            let partial = folder.appendingPathExtension("partial")
            try? FileManager.default.removeItem(at: partial)
            try FileManager.default.createDirectory(at: partial, withIntermediateDirectories: true)
            for file in try await API.files(song.id) {
                let (temp, response) = try await URLSession.shared.download(from: file.url)
                guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                    throw API.Failure(message: "Couldn't download \(file.name).")
                }
                try FileManager.default.moveItem(at: temp, to: partial.appendingPathComponent(file.name))
            }
            if let updated = song.updatedAt {   // which version this is (see isOutdated)
                try String(updated).write(to: partial.appendingPathComponent(Store.versionFile), atomically: true, encoding: .utf8)
            }
            try? FileManager.default.removeItem(at: folder)
            try FileManager.default.moveItem(at: partial, to: folder)
            try await API.markDownloaded(song.id)   // the cloud copy is deleted now
            if let i = songs.firstIndex(where: { $0.id == song.id }) { songs[i].downloaded = true }
            remember()
        } catch {
            message = "Download of \(song.displayTitle) failed: \(error.localizedDescription)"
        }
    }

    func retry(_ song: API.Song) async {
        do { try await API.retry(song.id); await refresh() } catch { message = error.localizedDescription }
    }

    func delete(_ song: API.Song) async {
        try? FileManager.default.removeItem(at: Store.folder(for: song.id))
        songs.removeAll { $0.id == song.id }
        remember()
        try? await API.remove(song.id)
    }
}
