# Voice set "default"

Every role is a fixed, synthetic voice. Each `<role>.wav` (44.1 kHz mono, 6 to 7 s) plus
`<role>.txt` (its exact transcript) is the audio prompt Dia continues from, so a role keeps
one voice across lines.

| Role | Source | License |
|---|---|---|
| anchor | Dia 1.6B (nari-labs/Dia-1.6B-0626), unprompted, seed 100, temperature 1.4 (take v00 of 8): 10.1 s, median f0 202 Hz. Replaced the first pick (6.4 s, 184 Hz) on 2026-12-05: with it 13 of 26 anchor chunks came out male-sounding; with this one 6 of 8 previously failing lines passed the role gate on the first take | Apache-2.0 model output |
| coanchor | Kokoro v1.0 voice am_michael | Apache-2.0 |
| male | Kokoro v1.0 voice bm_george | Apache-2.0 |
| guest_male | Kokoro v1.0 voice am_fenrir | Apache-2.0 |
| female | Kokoro v1.0 voice bf_emma | Apache-2.0 |
| guest_female | Kokoro v1.0 voice af_bella | Apache-2.0 |

No real person's recording is used. Kokoro clips were resampled 24 kHz to 44.1 kHz. Dia
re-synthesises the voice through its own codec, so the timbre carries over; how much of
Kokoro's flat delivery carries over too was not measured separately.
