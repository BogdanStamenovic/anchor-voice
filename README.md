# anchor-voice

A batch text-to-speech CLI that renders morning-brief's script with Chatterbox: an anchor, a
co-anchor and quote voices, each cloned from a short reference clip. It whisper-checks every
line and retries the bad ones.

Dia 1.6B and fish-speech 1.5 were engines here until 2026-12-07. Both were measured on the
same script and dropped; the numbers are under [Why Chatterbox](#why-chatterbox).

## How it works

```
shots.json ──> anchor-voice (stdlib front end, takes the shared GPU lock)
                 └─> chatterbox worker (own venv): per line, or per turn of a dialogue,
                       clone the role's reference clip, generate, whisper large-v3-turbo check,
                       retry with a new seed while WER > 0.12 or the pace is implausible,
                       keep the best take
               ──> DIR/<id>.wav + DIR/manifest.json
```

- **Fixed voices.** A voice set is six `<role>.wav` clips (5-7 s) plus transcripts. The repo
  ships `voices/default/` (synthetic, sources in its SOURCES.md); `anchor-voice cast` builds
  others from a candidate pool (see [Casting](#casting)).
- **Dialogues** (`[S1]`/`[S2]` with a `cast`) are rendered turn by turn, each turn in its own
  role's cloned voice, and joined with 0.35 s gaps.
- **Nonverbals** from morning-brief's whitelist (`(laughs) (chuckle) (sighs)` ...) are
  dropped; Chatterbox would read them aloud.
- **The feedback loop:** whisper WER against the text (tags removed, numbers normalised) plus
  a words-per-second band (1.2-4.8). Best take wins.
- **Why the heavy parts live elsewhere:** the engine venv (torch, ~6 GB), the weights and
  caches go under `ANCHOR_VOICE_HOME` (`/mnt/anchor-voice`, an ext4 image on the Windows
  disk, when mounted), because root on archserver has about 1 GB free.

## Install

```bash
ownbox install anchor-voice --yes
anchor-voice doctor
```

`setup` builds the front-end venv and the Chatterbox venv and downloads the weights. `update`
reruns the same steps (downloads are skipped when present) and deletes what older versions
installed for Dia and Fish (venvs and weights, about 17 GB). `remove` asks before deleting
venvs and weights.

## Usage

```bash
anchor-voice batch --voice default --in shots.json --out DIR
anchor-voice cast NAME anchor=F6 coanchor=M4 ...
anchor-voice engines
anchor-voice doctor
```

`shots.json`:

```json
[{"id": "s00_00", "text": "Good morning.", "speaker": "anchor", "cast": null},
 {"id": "s04_00", "text": "[S1] Matthew Prince put it bluntly. [S2] Do not ignore this.",
  "speaker": "anchor", "cast": {"S1": "anchor", "S2": "guest_male"}}]
```

Roles: `anchor`, `coanchor`, `male`, `female`, `guest_male`, `guest_female`.
`DIR/manifest.json` lists `id, path, duration_s, engine, voice, speaker, cast, wer, takes`, and
`degraded: true` for a line kept although it never passed the check. Exit 0 only when every
line was produced.

| Option | Default | Meaning |
|---|---|---|
| `--takes` | 3 | max takes per line |
| `--budget` | 2100 s | no new retry round starts after this |
| `--fresh` | off | ignore an earlier run's finished takes in the same `--out` |
| `ANCHOR_VOICE_GPU_LOCK` | `/tmp/morning-brief-gpu.lock` | flock path; empty disables it |
| `ANCHOR_VOICE_VERBOSE=1` | | show the per-take log |

## Why Chatterbox

Measured 2026-12-07 on the same 43-line script (1,247 words, 5 dialogues), whisper
large-v3-turbo WER and a role gate (speaker embedding plus pitch band):

| | Dia 1.6B | Chatterbox | fish-speech 1.5 |
|---|---|---|---|
| mean WER | 0.123 | 0.036 | 0.028 |
| single-speaker lines in the wrong gender | 6/38 | **0/38** | 0/38 |
| UTMOS mean (a screen for broken audio only) | 3.35 | **4.45** | 4.24 |
| wall time, 43 lines | ~35 min | **281 s** | 369-830 s |

- **Dia** had the most life in its delivery, and Bogdan preferred it by ear. It could not
  hold its roles: the anchor turned male and the co-anchor female on about one line in four
  to seven. That happened with every reference tried: synthetic clips, cloned friends'
  voices, and Expresso and LibriTTS-R actors. It also dropped final words (3 of 7 test lines),
  and long reference clips cut dialogues short. He called it on 2026-12-07: "this isn't working".
- **fish-speech 1.5** was accurate and never swapped genders, but to his ear it was robotic.
  Its newer S1-mini model is gated on HuggingFace.
- **Dia2-2B** sounded robotic after the bf16 cast it needs to fit 8 GB.

## Limitations

- **Chatterbox reads nonverbals as words**, so they are stripped. Laughs and sighs from the
  script are lost.
- **The checks only measure words and pace.** Odd prosody, or a name whisper still guesses
  right, passes.
- **English only.** Serbian names are pronounced approximately.
- **Cloned voices carry the reference's accent.** English pins made from Serbian recordings
  sounded accented to him, so pins should be native English recordings.

## Casting

`anchor-voice cast NAME anchor=F3 coanchor=M2 ...` builds a named voice set from a
candidate pool: a directory of `<ID>.wav` (a 5–7 s pin) and `<ID>.txt` (its transcript),
plus an optional `pool.json`. The default pool is `/mnt/anchor-voice/lab/pool`. Roles you
leave out come from `--base` (default: `default`). Casts live in `/mnt/anchor-voice/casts/NAME`
(set `ANCHOR_VOICE_CASTS` to move them), and `--voice NAME` finds them before the
repo's own sets. `cast --list` shows the pool and the existing casts.

The pool of 2026-12-07 holds Expresso voice actors (CC-BY-NC-4.0) and LibriTTS-R
narrators (CC-BY-4.0). Both are recordings their speakers released for speech research.
Real-person pins are kept out of git.

Keep pins to 5-7 s of clean, native English speech: the clone copies accent and room as well as voice.
