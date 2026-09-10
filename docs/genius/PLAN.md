# Genius: lyrics + annotations for *No One Does It Solo Only*

Goal (xian): every song on the record has its lyrics on Genius, and the
liner-note knowledge from layersofmeta.com is findable there — "even if nobody
ever cares but me, if anyone ever looks this info will be there to find."

Not a rush job. Runs in the Cowork session via Chrome, in bursts.

## Where things stand (scouted 2026-09-10, read-only, logged out)

- Artist page: https://genius.com/artists/Layers-of-meta — **Verified Artist**
  (@mediajunkie), artist bio present ("History of Layers of Meta, Volume 1").
- Album page: https://genius.com/albums/Layers-of-meta/No-one-does-it-solo-only
  — album bio present (verified), credits present. **4 of 12 tracks exist.**
- No lyric annotations exist on any song yet. One song bio exists (Sham Song,
  pasted from the site's Song Notes).
- xian has edit rights (earned at initial upload, after interacting with a mod).
- Source corpus for lyrics + annotation material: `site-corpus/*.md` — one file
  per song pulled from layersofmeta.com/songs/<slug>/ (lyrics, personnel,
  recording-date table, Song Notes). Regenerable; raw HTML gitignored.
- Genius is blocked from Claude's cloud fetcher; all Genius reads/writes go
  through xian's Chrome (Claude in Chrome extension).

## Song inventory

| # | Song | Genius page | Lyrics | Song bio | Lyric annotations |
|---|------|-------------|--------|----------|-------------------|
| 1 | All I Know | https://genius.com/Layers-of-meta-all-i-know-lyrics | ✅ | — | — |
| 2 | Sham Song (Chanson) | https://genius.com/Layers-of-meta-sham-song-chanson-lyrics | ✅ | ✅ (site notes) | — |
| 3 | Saint Lucifer | https://genius.com/Layers-of-meta-saint-lucifer-lyrics | ✅ | — | — |
| 4 | Giving Zoo Wolves Lessons in Music | https://genius.com/Layers-of-meta-giving-zoo-wolves-lessons-in-music-lyrics | ✅ | — | — |
| 5 | Carnegie Hill | https://genius.com/Layers-of-meta-carnegie-hill-lyrics | ✅ | — | — |
| 6 | Dirty Ol' Sunshine | https://genius.com/Layers-of-meta-dirty-ol-sunshine-lyrics | ✅ | — | — |
| 7 | Memory Lane | https://genius.com/Layers-of-meta-memory-lane-lyrics | ✅ | — | — |
| 8 | The Long Haired Kings | https://genius.com/Layers-of-meta-the-long-haired-kings-lyrics | ✅ | — | — |
| 9 | Moses Took Us to the Water | https://genius.com/Layers-of-meta-moses-took-us-to-the-water-lyrics | ✅ | — | — |
| 10 | Some Other Time | ❌ not created | | | |
| 11 | Down to the Mountain | ❌ not created | | | |
| 12 | The Ghost Door | ❌ not created | | | |

Conventions observed on the 4 existing pages (match them for the other 8):
- Section tags in square brackets on their own line: `[Verse]`, `[Chorus]`,
  `[Bridge]`, `[Outro]` (the site's lyrics have no tags — add them).
- Metadata filled: primary artist Layers of Meta; album + track #; release
  date **June 11, 2025**; producer David Gans; writer Christian Crumlish;
  per-instrument credits from the site's Personnel list; Mixing + Mastering
  Engineer Jeremy Goody; Recorded At Goody Sound; tags (Rock / Americana /
  Singer-Songwriter / Folk Rock as fits).
- Song bio = the site's Song Notes, prefixed "from layersofmeta.com:" and
  quoted (Sham Song precedent). Cheap to replicate for all 12.

## The 3-step process

### Step 1 — Loom/Cowork adds the 8 missing songs (needs xian logged in to Genius in Chrome)
For each song, in album order:
1. Open the new-song form (https://genius.com/songs/new — form to be confirmed
   once logged in), fill title / artist / album+track / date / lyrics
   (from `site-corpus/<slug>.md`, section-tagged) / credits / tags.
2. Save, verify the page renders and the album tracklist shows the track in
   the right slot, record the URL in the table above.
3. Add the song bio from Song Notes (same pattern as Sham Song) — and, since
   we're there, do this for the 3 existing songs that lack one.
4. Commit the updated table after each song so a break mid-run loses nothing.

Every write is one song at a time, page verified before moving on.

### Step 2 — Loom proposes annotations (no Genius access needed)
Output: `annotations/<slug>.md` per song — a list of `line(s) → proposed
annotation text → source` entries. Sources, in priority order:
- the site's Song Notes and recording-date session details (and the per-date
  session-diary posts those dates link to, if they add anything);
- the site's About the album / About the band pages;
- xian's own explanations in conversation;
- Loom's own reading (allusions, wordplay, structure) — clearly labelled as
  inference, not fact, so xian can accept/reject/rewrite.
Each entry sized for a Genius annotation (a few sentences; Genius favors
specific, sourced, non-obvious explanation over paraphrase).

### Step 3 — xian submits annotations
xian selects lyric ranges on Genius and pastes/adapts the proposals by his own
judgment. Loom can stage a clipboard-ready version per song on request.

## Open questions for xian
- Saint Lucifer is listed as "(Ft. Robert Wade)" on Genius; no other song has
  a featured artist though the same people sing on several. Intentional, or a
  form artifact to remove?
- Should the 8 new songs get any per-song release date other than the album's
  June 11, 2025? (Site lyric copyrights vary 2022–2023; Genius wants release.)
- Song bio: paste the site's Song Notes verbatim on all 12 (Sham Song
  precedent), or only where you'd write something Genius-specific?

## Log
- 2026-09-10 (Step 1 running) — Carnegie Hill + Dirty Ol' Sunshine created with lyrics, full credits, Recorded At, language, album, date. Findings: artist-side Add Song form = https://genius.com/songs/new; per-instrument credits go in via Edit Metadata → "Add additional credits" (roles must already exist in Genius's list — "Electric Ukulele" doesn't, "Ukulele" does); Recorded At + Language live under Tags, Albums & Metadata. New songs land on the album with NO track number — fix once at the end via album page → Edit Tracklist. "Mark Lyrics Complete" button state unverified.
- 2026-09-10 (cont.) — Memory Lane, The Long Haired Kings, Moses Took Us to the Water created with full credits. Created a new Genius artist entity "Joe Kyle Jr." (none existed; a bare "Joe Kyle" exists but is presumably someone else). Role-name mappings used: upright bass → "Double Bass"; electric ukulele → "Ukulele"; shakers → "Shaker"; hand brushes → "Percussion".
- 2026-09-10 — Scouting pass done (inventory above); site corpus pulled;
  plan written. Next: xian logs into Genius in Chrome → Step 1 begins with
  Carnegie Hill.
