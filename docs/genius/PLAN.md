# Genius: lyrics + annotations for *No One Does It Solo Only*

Goal (xian): every song on the record has its lyrics on Genius, and the
liner-note knowledge from layersofmeta.com is findable there — "even if nobody
ever cares but me, if anyone ever looks this info will be there to find."

Not a rush job. Runs in the Cowork session via Chrome, in bursts.

## Where things stand (scouted 2026-09-10, read-only, logged out)

- Artist page: https://genius.com/artists/Layers-of-meta — **Verified Artist**
  (@mediajunkie), artist bio present ("History of Layers of Meta, Volume 1").
- Album page: https://genius.com/albums/Layers-of-meta/No-one-does-it-solo-only
  — album bio present (verified), credits present. **All 12 tracks exist (8 added 2026-09-10).**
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
| 1 | All I Know | https://genius.com/Layers-of-meta-all-i-know-lyrics | ✅ | ✅ | proposals |
| 2 | Sham Song (Chanson) | https://genius.com/Layers-of-meta-sham-song-chanson-lyrics | ✅ | ✅ (site notes) | — |
| 3 | Saint Lucifer | https://genius.com/Layers-of-meta-saint-lucifer-lyrics | ✅ | ✅ | proposals |
| 4 | Giving Zoo Wolves Lessons in Music | https://genius.com/Layers-of-meta-giving-zoo-wolves-lessons-in-music-lyrics | ✅ | ✅ | proposals |
| 5 | Carnegie Hill | https://genius.com/Layers-of-meta-carnegie-hill-lyrics | ✅ | held: expand | proposals |
| 6 | Dirty Ol' Sunshine | https://genius.com/Layers-of-meta-dirty-ol-sunshine-lyrics | ✅ | pending (throttle) | proposals |
| 7 | Memory Lane | https://genius.com/Layers-of-meta-memory-lane-lyrics | ✅ (writer fixed) | held: names | proposals |
| 8 | The Long Haired Kings | https://genius.com/Layers-of-meta-the-long-haired-kings-lyrics | ✅ | ✅ | proposals |
| 9 | Moses Took Us to the Water | https://genius.com/Layers-of-meta-moses-took-us-to-the-water-lyrics | ✅ | ✅ | proposals |
| 10 | Some Other Time | https://genius.com/Layers-of-meta-some-other-time-lyrics | ✅ | pending (throttle) | proposals |
| 11 | Down to the Mountain | https://genius.com/Layers-of-meta-down-to-the-mountain-lyrics | ✅ | held: names | proposals |
| 12 | The Ghost Door | https://genius.com/Layers-of-meta-the-ghost-door-lyrics | ✅ | pending (throttle) | proposals |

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

## NEXT — for xian (≈2 min, needs a real mouse)
Genius's tracklist editor is drag-and-drop and ignores synthetic drags, so the
8 new songs sit in an "Unnumbered" bucket under the album. To fix:
1. Open https://genius.com/albums/Layers-of-meta/No-one-does-it-solo-only
2. Click **Edit Tracklist** → drag each row from "Unnumbered" onto the
   "DROP HERE TO ADD AS TRACK N" bar, in this order: Carnegie Hill, Dirty Ol'
   Sunshine, Memory Lane, The Long Haired Kings, Moses Took Us to the Water,
   Some Other Time, Down to the Mountain, The Ghost Door
3. Click **Save**.

## Open questions for xian
- ~~Saint Lucifer featuring~~ — answered: it was the single; only track with a featuring.
- ~~Release dates~~ — answered: all share June 11, 2025.
- ~~Song bios~~ — answered: use Song Notes as bio on all 12, but Loom reviews
  each for tone/context first and flags where an edit is warranted (→ next step).
- New Genius artist entities created during credits (didn't exist): Joe Kyle
  Jr., Sarah Gronquist, Amyellyn Kessler. Worth a glance that they're not
  duplicates of existing pages under variant spellings.

## Status artifact
Review page (step 3 working surface; verdicts/notes stored in its db, readable by Loom): https://claude.ai/code/artifact/3326b709-d005-486b-a69f-2999884b735d

Live working surface (kept current by Loom): https://claude.ai/code/artifact/8edc3c3a-7f02-4e3d-b844-efa137aa6ae3

## Push route
Commits from Cowork push via the host shell (osascript `do shell script`), per dispatch-git-durability. Origin is now SSH (`git@github.com:Design-in-Product/layersofmeta.git`); the stored HTTPS credential was `mediajunkie`, which lacks org write access.

## Log
- 2026-09-10 (evening) — Bios posted (verbatim Song Notes) on All I Know, Saint Lucifer, Zoo Wolves, Long Haired Kings, Moses. Genius throttled the account ("Chill out! You're moving too fast") mid-run: Ghost Door bio typed but unsaved; Dirty Ol' Sunshine + Some Other Time not yet pasted; Carnegie Hill / Memory Lane / Down to the Mountain held for xian's edit call (see annotations/*.md Bio sections). Memory Lane Writer credit fixed to add Peter K. Hirsch (existing Genius artist). Step 2 proposals written for all 12 in annotations/; 16 people pages added to site-corpus/people/.
- 2026-09-10 (Step 1 running) — Carnegie Hill + Dirty Ol' Sunshine created with lyrics, full credits, Recorded At, language, album, date. Findings: artist-side Add Song form = https://genius.com/songs/new; per-instrument credits go in via Edit Metadata → "Add additional credits" (roles must already exist in Genius's list — "Electric Ukulele" doesn't, "Ukulele" does); Recorded At + Language live under Tags, Albums & Metadata. New songs land on the album with NO track number — fix once at the end via album page → Edit Tracklist. "Mark Lyrics Complete" button state unverified.
- 2026-09-10 (cont. 2) — Some Other Time, Down to the Mountain, The Ghost Door created. **Step 1 lyrics+credits complete for all 12.** Tracklist numbering blocked on drag-and-drop (see NEXT). Remaining Step 1 item: song bios (11 of 12 lack one) — pending Loom's per-song review of Song Notes.
- 2026-09-10 (cont.) — Memory Lane, The Long Haired Kings, Moses Took Us to the Water created with full credits. Created a new Genius artist entity "Joe Kyle Jr." (none existed; a bare "Joe Kyle" exists but is presumably someone else). Role-name mappings used: upright bass → "Double Bass"; electric ukulele → "Ukulele"; shakers → "Shaker"; hand brushes → "Percussion".
- 2026-09-10 — Scouting pass done (inventory above); site corpus pulled;
  plan written. Next: xian logs into Genius in Chrome → Step 1 begins with
  Carnegie Hill.
