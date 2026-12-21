import SwiftUI

struct ContentView: View {
    @EnvironmentObject var store: Store
    @State private var hasPasscode = !API.passcode.isEmpty
    @State private var path: [String] = []

    var body: some View {
        if !hasPasscode {
            SetupView { hasPasscode = true; AppDelegate.askForNotifications() }
        } else {
            NavigationStack(path: $path) {
                SongList()
                    .navigationTitle("Earshot")
                    .navigationDestination(for: String.self) { id in
                        if let song = store.songs.first(where: { $0.id == id }) {
                            LessonView(song: song)
                        }
                    }
            }
            .task { AppDelegate.askForNotifications(); store.startPolling() }
            .onChange(of: store.openSong) { _, id in
                guard let id else { return }
                store.openSong = nil
                if let song = store.songs.first(where: { $0.id == id }), store.isSaved(song) { path = [id] }
            }
        }
    }
}

struct SongList: View {
    @EnvironmentObject var store: Store

    var body: some View {
        List {
            Section { AddSong() }
            if let note = store.message {
                Section { Text(note).foregroundStyle(.red).font(.callout) }
            }
            Section {
                ForEach(store.songs) { song in
                    if store.isSaved(song) {
                        NavigationLink(value: song.id) { SongRow(song: song) }
                    } else {
                        SongRow(song: song)
                    }
                }
                .onDelete { rows in
                    let doomed = rows.map { store.songs[$0] }
                    Task { for song in doomed { await store.delete(song) } }
                }
            } header: {
                HStack {
                    Text("Songs")
                    Spacer()
                    PCStatus(lastSeen: store.workerLastSeen)
                }
            } footer: {
                if store.songs.isEmpty {
                    Text("Search for a song or paste a YouTube link above. Your PC makes the lesson and this phone gets a notification when it's ready.")
                }
            }
        }
        .refreshable { await store.refresh() }
    }
}

/// Type a song name to search YouTube, or paste a link.
struct AddSong: View {
    @EnvironmentObject var store: Store
    @State private var link = ""                       // a link, or words to search for
    @State private var picked: API.SearchResult?       // chosen from the search results
    @State private var searching: String?              // words being searched (shows the results)
    @State private var guitar = true
    @State private var piano = true
    @State private var sheet = ""                      // the original sheet music, if there's a link
    @State private var sending = false

    private var words: String { link.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var isLink: Bool { API.looksLikeYouTube(link) }
    private var chosenURL: String? { picked?.url ?? (isLink ? link : nil) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let picked {
                HStack(spacing: 12) {
                    VideoRow(video: picked)
                    Spacer(minLength: 0)
                    Button { self.picked = nil } label: {
                        Image(systemName: "xmark.circle.fill").font(.title3).foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Choose another song")
                }
            } else {
                HStack {
                    TextField("Search YouTube or paste a link", text: $link)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.search)
                        .onSubmit { if !isLink && !words.isEmpty { searching = words } }
                    if words.isEmpty || isLink {
                        Button("Paste") {
                            if let text = UIPasteboard.general.string { link = text }
                        }
                        .buttonStyle(.bordered)
                    } else {
                        Button("Search") { searching = words }
                            .buttonStyle(.bordered)
                    }
                }
            }
            if piano {
                TextField("Sheet music link, if you have one", text: $sheet)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .font(.callout)
            }
            HStack {
                Toggle("Guitar", isOn: $guitar).toggleStyle(.button)
                Toggle("Piano", isOn: $piano).toggleStyle(.button)
                Spacer()
                Button {
                    guard let url = chosenURL else { return }
                    sending = true
                    Task {
                        let parts = (guitar ? ["guitar"] : []) + (piano ? ["piano"] : [])
                        let sheetLink = piano ? sheet.trimmingCharacters(in: .whitespacesAndNewlines) : ""
                        if await store.add(url: url, parts: parts, sheet: sheetLink) { link = ""; picked = nil; sheet = "" }
                        sending = false
                    }
                } label: {
                    if sending { ProgressView() } else { Text("Make lesson").bold() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(sending || chosenURL == nil || !(guitar || piano))
            }
        }
        .padding(.vertical, 4)
        .sheet(item: Binding(get: { searching.map(SearchWords.init) }, set: { searching = $0?.text })) { start in
            SearchSheet(words: start.text) { video in
                picked = video
                link = ""
                searching = nil
            }
        }
        .onAppear {
            // a YouTube link copied from the YouTube app's Share > Copy link
            if link.isEmpty, UIPasteboard.general.hasURLs,
               let text = UIPasteboard.general.string, API.looksLikeYouTube(text) {
                link = text
            }
        }
    }
}

private struct SearchWords: Identifiable {
    let text: String
    var id: String { text }
}

/// YouTube results for the typed words; tap one to choose it.
struct SearchSheet: View {
    let words: String
    let choose: (API.SearchResult) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var results: [API.SearchResult]?
    @State private var problem: String?

    var body: some View {
        NavigationStack {
            Group {
                if let problem {
                    ContentUnavailableView("Search didn't work", systemImage: "exclamationmark.triangle",
                                           description: Text(problem))
                } else if let results, results.isEmpty {
                    ContentUnavailableView.search(text: query)
                } else if let results {
                    List(results) { video in
                        Button { choose(video) } label: { VideoRow(video: video) }
                            .buttonStyle(.plain)
                    }
                    .listStyle(.plain)
                } else {
                    ProgressView("Searching YouTube…")
                }
            }
            .navigationTitle("Choose a song")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } } }
            .searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always))
            .onSubmit(of: .search) { Task { await search() } }
        }
        .task { query = words; await search() }
    }

    private func search() async {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        results = nil
        problem = nil
        do { results = try await API.search(q) } catch { problem = error.localizedDescription }
    }
}

/// Thumbnail, title, channel and length of one YouTube video.
struct VideoRow: View {
    let video: API.SearchResult

    var body: some View {
        HStack(spacing: 12) {
            AsyncImage(url: video.thumbnail) { image in
                image.resizable().scaledToFill()
            } placeholder: { Color.secondary.opacity(0.2) }
            .frame(width: 96, height: 54)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay(alignment: .bottomTrailing) {
                Text(video.length)
                    .font(.caption2.monospacedDigit().bold())
                    .padding(.horizontal, 4).padding(.vertical, 1)
                    .background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 3))
                    .foregroundStyle(.white)
                    .padding(3)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(video.title).font(.subheadline.weight(.semibold)).lineLimit(2)
                Text(video.channel).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .contentShape(Rectangle())
    }
}

struct SongRow: View {
    @EnvironmentObject var store: Store
    let song: API.Song

    var body: some View {
        HStack(spacing: 12) {
            AsyncImage(url: URL(string: "https://i.ytimg.com/vi/\(song.videoId)/mqdefault.jpg")) { image in
                image.resizable().scaledToFill()
            } placeholder: { Color.secondary.opacity(0.2) }
            .frame(width: 64, height: 36)
            .clipShape(RoundedRectangle(cornerRadius: 4))

            VStack(alignment: .leading, spacing: 2) {
                Text(song.displayTitle).font(.headline).lineLimit(1)
                if let artist = song.artist, !artist.isEmpty {
                    Text(artist).font(.subheadline).foregroundStyle(.secondary).lineLimit(1)
                }
                status
            }
        }
    }

    @ViewBuilder var status: some View {
        let parts = song.parts.map(\.capitalized).joined(separator: " + ")
        if store.isSaved(song) {
            Text(parts).font(.caption).foregroundStyle(.secondary)
        } else if store.downloading.contains(song.id) {
            Label("Downloading…", systemImage: "arrow.down.circle").font(.caption).foregroundStyle(.blue)
        } else {
            switch song.status {
            case "queued":
                Label("Waiting for your PC", systemImage: "clock").font(.caption).foregroundStyle(.secondary)
            case "working":
                Label(song.step ?? "Working", systemImage: "gearshape.2").font(.caption).foregroundStyle(.orange)
            case "failed":
                HStack {
                    Text(song.error ?? "Failed").font(.caption).foregroundStyle(.red).lineLimit(2)
                    Button("Try again") { Task { await store.retry(song) } }.font(.caption).buttonStyle(.bordered)
                }
            default:
                if song.downloaded == true {
                    Text("Saved on another phone").font(.caption).foregroundStyle(.secondary)
                } else {
                    Button("Download") { Task { await store.download(song) } }.font(.caption).buttonStyle(.bordered)
                }
            }
        }
    }
}

/// When the PC last checked for work: if it's off or asleep, nothing gets made.
struct PCStatus: View {
    let lastSeen: Date?

    var body: some View {
        TimelineView(.periodic(from: .now, by: 30)) { context in
            let minutes = lastSeen.map { Int(context.date.timeIntervalSince($0) / 60) }
            if let minutes, minutes < 5 {
                Label("PC on", systemImage: "desktopcomputer").foregroundStyle(.green)
            } else if let minutes {
                Label("PC last seen \(minutes < 120 ? "\(minutes) min" : "\(minutes / 60) h") ago",
                      systemImage: "desktopcomputer").foregroundStyle(.orange)
            } else {
                Label("PC not seen yet", systemImage: "desktopcomputer").foregroundStyle(.secondary)
            }
        }
        .font(.caption)
        .textCase(nil)
    }
}

struct SetupView: View {
    var done: () -> Void
    @State private var code = ""
    @State private var checking = false
    @State private var problem: String?

    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: "ear.and.waveform").font(.system(size: 64)).foregroundStyle(.tint)
            Text("Earshot").font(.largeTitle.bold())
            Text("Enter the passcode for your Earshot server.")
                .multilineTextAlignment(.center).foregroundStyle(.secondary)
            SecureField("Passcode", text: $code)
                .textFieldStyle(.roundedBorder)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
            if let problem { Text(problem).foregroundStyle(.red).font(.callout) }
            Button {
                checking = true
                Task {
                    Keychain.write("passcode", code.trimmingCharacters(in: .whitespacesAndNewlines))
                    do { _ = try await API.songs(); done() } catch {
                        problem = error.localizedDescription
                        Keychain.write("passcode", "")
                    }
                    checking = false
                }
            } label: {
                if checking { ProgressView() } else { Text("Continue").bold().frame(maxWidth: .infinity) }
            }
            .buttonStyle(.borderedProminent)
            .disabled(code.isEmpty || checking)
        }
        .padding(32)
    }
}
