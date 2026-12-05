# anchor-voice

A batch text-to-speech CLI that renders morning-brief's script, an anchor, a co-anchor and
quote/interview voices, with Nari Labs' Dia 1.6B. It whisper-checks every line and retries
the bad ones; Chatterbox takes over for any line Dia still fails.

## How it works

```
shots.json ──> anchor-voice (stdlib front end, takes the shared GPU lock)
                 ├─> dia worker (own venv): per line or dialogue, prepend the fixed audio
                 │     prompt of its role(s) as [S1]/[S2], generate, whisper large-v3-turbo check,
                 │     retry with a new seed while WER > 0.12 or the pace is implausible,
                 │     keep the best take
                 └─> chatterbox worker (own venv), only for lines Dia could not get right
               ──> DIR/<id>.wav + DIR/manifest.json
```

- **Fixed voices.** Every role in `voices/default/` is a 6-7 s synthetic clip plus its exact
  transcript (sources and licenses in `voices/default/SOURCES.md`). Dia continues from that
  prompt, so a role sounds the same in every line. Dia without a prompt picks a new voice
  per seed; measured on Dia2: an unprompted S2 meant to be male came out female.
- **Dialogues are one generation.** An item with `cast` is rendered as a single Dia pass
  with `[S1]`/`[S2]` turns, so the exchange flows; both roles' prompts are prepended.
- **Nonverbals** from the whitelist `(laughs) (chuckles) (clears throat) (sighs) (gasps)
  (sniffs) (inhales) (exhales) (groans) (coughs)` go to Dia as is and are stripped before
  the whisper comparison. Chatterbox drops them.
- **The feedback loop:** whisper WER against the text (tags and nonverbals removed,
  numbers normalised) plus a words-per-second sanity band (1.2-4.8) that catches Dia's
  occasional runaway takes. Best take wins; retries stop starting after `--budget` seconds.
- **Long lines are chunked.** Dia's decoder holds 3072 frames (about 35 s) *including* the
  6-13 s voice prompt, and its output gets rushed past about 20 s. Lines are split at
  sentence (and, for dialogues, turn) boundaries into chunks of at most 34 words, rendered
  and checked separately, and joined with 0.25 s gaps. The first production run (2026-12-05,
  43 lines) died on exactly the 6 longest lines before this existed.
- **Crash-safe and resumable.** `results-dia.json` is rewritten after every take and chunk
  wavs live in `DIR/.work/units/`. If the worker dies, the finished chunks are still joined
  and used. Rerunning the same `--in`/`--out` skips chunks that already passed (`--fresh`
  starts over). Fallback wavs are rendered in `DIR/.work/chatterbox/` and copied in only for
  lines Dia has nothing for, so they never overwrite a Dia take. The worker log is
  `DIR/.work/dia.log`.
- **Why the heavy parts live elsewhere:** the engine venvs (torch, ~5 GB each), the weights
  (~10 GB) and caches go under `ANCHOR_VOICE_HOME` (`/mnt/anchor-voice`, an ext4 image on the
  Windows disk, when mounted), because root on archserver has about 1 GB free.

## Install

```bash
ownbox install anchor-voice --yes
anchor-voice doctor
```

`setup` builds the light front-end venv, both engine venvs, and downloads the weights.
`update` reruns the same steps; downloads are skipped when the files exist, so the weights
are kept. `remove` asks before deleting venvs and weights (keeps them when non-interactive).

## Usage

```bash
anchor-voice batch --engine dia --voice default --in shots.json --out DIR [--style news]
anchor-voice engines
anchor-voice doctor
```

`shots.json`:

```json
[{"id": "s00_00", "text": "Good morning.", "speaker": "anchor", "cast": null},
 {"id": "s04_00", "text": "[S1] Matthew Prince put it bluntly. [S2] Do not ignore this.",
  "speaker": "anchor", "cast": {"S1": "anchor", "S2": "male"}}]
```

Roles: `anchor` (female lead), `coanchor` (male), `male`, `female`, `guest_male`,
`guest_female`. `DIR/manifest.json` lists `id, path, duration_s, engine, voice, speaker,
cast, wer, takes` and `degraded: true` for a line kept although it never passed the check.
Exit 0 only when every line was produced.

| Option | Default | Meaning |
|---|---|---|
| `--takes` | 3 | max Dia takes per line |
| `--batch` | 1 (`ANCHOR_VOICE_BATCH`) | lines per Dia forward pass |
| `--budget` | 2100 s | no new retry round starts after this |
| `--fallback` | chatterbox | engine for lines Dia failed, or `none` |
| `--fresh` | off | ignore an earlier run's finished takes in the same `--out` |
| `--compile` (`ANCHOR_VOICE_COMPILE=1`) | off | torch.compile the decoder; not yet measured here |
| `ANCHOR_VOICE_GPU_LOCK` | `/tmp/morning-brief-gpu.lock` | flock path; empty disables it (for a caller already holding the lock) |
| `ANCHOR_VOICE_VERBOSE=1` | | show the per-take log |

## Limitations

- **Dia does not reliably hold a role's voice.** On the 2026-12-05 brief (43 lines, 50 chunks),
  with the first anchor prompt, only 19 of 38 single-speaker lines were nearest their own
  role by speaker embedding; anchor lines came out at 85-127 Hz (male-sounding) and a
  co-anchor line at 218 Hz. Chatterbox on the same lines: 38 of 38. The role gate (embedding
  gender + pitch band) now catches this and re-rolls, but every re-roll costs about 30 s.
  The longer anchor prompt (see SOURCES.md) roughly doubled the first-take pass rate on the
  hard lines; it did not make drift go away.
- **The role gate is a screen.** Resemblyzer and pyin both err: pyin halves or doubles pitch
  on creaky or noisy audio (a 399 Hz "female" reading on a non-speech take), and the
  Kokoro-made male references sit close to each other, so only gender flips count.
  Dialogue chunks are checked only for "both genders present in proportion", not per turn.
- **Speed.** Dia 1.6B on the RTX 4060: RTF 3.0-3.8 (about 20-55 s per 5-17 s chunk), so a
  45-line brief is about 35 min with the whisper retries alone, more with role re-rolls.
  `--batch 3` was not faster (a batch lasts as long as its longest member); `--compile` is
  not measured yet.
- **About 12 % of first takes are non-speech** (13-18 s of mumble that whisper transcribes as
  "Thank you." or "We'll be right back."). The whisper check catches them; they cost time.
- The whisper check only measures words: odd prosody, or a mispronounced name whisper still
  guesses right, passes.
- UTMOS rated flat Kokoro (4.50) and Chatterbox (4.45) above Dia (3.43); that predictor does
  not reward emphasis, so it was only used as a screen for broken audio.
- Dia is English only; Serbian place names are pronounced the English way.
- Dia2 is not an engine: its 2B weights are fp32 (7.5 GB) and do not fit 8 GB without a bf16
  cast, and the cast version sounded robotic to the listener.

## Measurements (2026-12-05, RTX 4060, 15 GB RAM)

Same 43-line production script (1,247 words, 5 dialogues), Dia (first anchor prompt) vs Chatterbox:

| | Dia 1.6B | Chatterbox |
|---|---|---|
| mean WER (whisper large-v3-turbo) | 0.045 | 0.042 |
| UTMOS mean | 3.43 | 4.45 |
| single-speaker lines nearest their own role | 19/38 | 38/38 |
| anchor consistency (mean pairwise cosine) | 0.74 | 0.95 |
| anchor vs co-anchor similarity (lower = more distinct) | 0.74 | 0.59 |
| wall time | ~35 min (two runs, 66 takes for 50 chunks) | 281 s |
| peak VRAM | 5.2 GB (+ whisper) | ~6 GB |

10-line test (2 dialogues, 1 nonverbal line), installed build: 10/10 lines, 321 s wall,
RTF 3.0, peak VRAM 4.7 GB. With batch 3: 420 s, RTF 4.3.

Failures seen and fixed: decoder overflow risk on long lines (chunking), whisper OOM next to
Dia's torch cache (killed the worker after ~40 takes, twice; now the cache is emptied and
the checker falls back to the CPU), results only written at the end (now per take, with
resume), "(chuckles)" (not in Dia's trained list) giving non-speech takes (now sent as
"(chuckle)").
