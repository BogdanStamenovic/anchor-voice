"""Fish worker: fish-speech 1.5 (Fish Audio's open weights). Same shape as the Chatterbox
worker: every role is cloned from its fixed reference clip and transcript, and a dialogue is
rendered turn by turn, so each turn is in exactly one cloned voice. Each turn is checked on
its own (whisper WER, pace band, and the VoiceCheck role gate) and re-rolled with a new seed
until it passes or --takes runs out; the line's WER is then measured on the joined audio."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .home import ROLES
from .qa import Checker, VoiceCheck, pace_ok
from .text import fish_text, spoken_words, turns

ACCEPT = 0.12   # turn WER at or below this (with pace and voice ok) ends its retries
USABLE = 0.35   # a line whose best turns are worse than this counts as failed -> fallback
GAP = 0.35      # seconds between turns, as in the Chatterbox worker
MODEL = os.environ.get("ANCHOR_VOICE_FISH_MODEL", "fishaudio/fish-speech-1.5")


def log(*a):
    print("[fish]", *a, file=sys.stderr, flush=True)


def load_decoder(ckpt: Path, device: str):
    """fish_speech.models.vqgan.inference.load_model, minus its import-time
    pyrootutils.setup_root(), which needs a '.project-root' marker that only exists in a git
    checkout and so raises when fish-speech is pip-installed."""
    import fish_speech
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    cfg_dir = Path(list(fish_speech.__path__)[0]) / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(cfg_dir)):
        cfg = compose(config_name="firefly_gan_vq")
    m = instantiate(cfg)
    sd = torch.load(ckpt, map_location=device, mmap=True, weights_only=True)
    sd = sd.get("state_dict", sd)
    if any("generator" in k for k in sd):
        sd = {k.replace("generator.", ""): v for k, v in sd.items() if "generator." in k}
    m.load_state_dict(sd, strict=False, assign=True)
    return m.eval().to(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--budget", type=float, default=2100.0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.7)
    ap.add_argument("--repetition-penalty", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--markers", action="store_true",
                    help="send Fish emotion markers for whitelisted nonverbals (S1-class models only)")
    # Compiled by default: measured 2026-12-07 on the 7-line set, generation RTF 0.92 -> 0.24
    # and wall 142 s -> 73 s. The first compile ever takes ~220 s; the inductor cache under
    # ANCHOR_VOICE_HOME/inductor brings later runs down to ~25 s of warm-up.
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction,
                    default=os.environ.get("ANCHOR_VOICE_FISH_COMPILE", "1") == "1")
    a = ap.parse_args()
    t_start = time.time()
    jobs = json.loads(Path(a.jobs).read_text())
    out, vdir = Path(a.out), Path(a.voices)
    res_path = Path(a.results)

    from huggingface_hub import snapshot_download
    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
    from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

    ck = Path(snapshot_download(MODEL, local_files_only=True))
    q = launch_thread_safe_queue(checkpoint_path=str(ck), device="cuda", precision=torch.bfloat16,
                                 compile=a.compile)
    dec = load_decoder(ck / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth", "cuda")
    eng = TTSInferenceEngine(llama_queue=q, decoder_model=dec, precision=torch.bfloat16, compile=a.compile)
    sr = dec.spec_transform.sample_rate
    log(f"{MODEL} loaded in {time.time() - t_start:.1f}s")
    chk = Checker()
    try:
        vchk = VoiceCheck(vdir, ROLES)
    except Exception as e:  # noqa: BLE001 - optional: without it only words are checked
        log(f"voice check unavailable ({e!r}); checking words only")
        vchk = None
    refs = {r: ServeReferenceAudio(audio=(vdir / f"{r}.wav").read_bytes(),
                                   text=(vdir / f"{r}.txt").read_text().strip())
            for r in ROLES if (vdir / f"{r}.wav").exists()}

    def say(role: str, text: str, seed: int) -> np.ndarray:
        req = ServeTTSRequest(text=text, references=[refs[role]], seed=seed, use_memory_cache="on",
                              max_new_tokens=2048, chunk_length=300, top_p=a.top_p,
                              repetition_penalty=a.repetition_penalty, temperature=a.temperature)
        for r in eng.inference(req):
            if r.code == "final":
                return np.asarray(r.audio[1], np.float32)
            if r.code == "error":
                raise r.error
        raise RuntimeError("no audio")

    udir = out / ".work" / "fish-turns"
    udir.mkdir(parents=True, exist_ok=True)
    stats = {"gen_s": 0.0, "audio_s": 0.0, "peak_vram_gb": 0.0, "errors": 0, "turns": 0, "takes": 0,
             "first_take_voice_fail": 0, "final_voice_fail": 0, "budget_hit": False}
    lines: dict[str, dict] = {}

    def save():
        st = {**stats, "gen_s": round(stats["gen_s"], 1), "audio_s": round(stats["audio_s"], 1),
              "rtf": round(stats["gen_s"] / stats["audio_s"], 3) if stats["audio_s"] else None,
              "wall_s": round(time.time() - t_start, 1)}
        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"lines": lines, "stats": st}, indent=1))
        os.replace(tmp, res_path)

    for j in jobs:
        cast = j.get("cast") or {}
        parts = [(cast.get(t, "anchor") if cast else (j.get("speaker") or "anchor"), s)
                 for t, s in turns(j["text"])]
        parts = [(r, s) for r, s in parts if spoken_words(s)]
        best_turns = []
        for ti, (role, s) in enumerate(parts):
            stats["turns"] += 1
            best = None
            for take in range(a.takes):
                if take > 0 and time.time() - t_start > a.budget:
                    stats["budget_hit"] = True
                    break
                base = zlib.crc32(f"{j['id']}/{ti}".encode()) if a.seed is None else a.seed
                seed = (base + 7919 * take) % 2**31
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                try:
                    w = say(role, fish_text(s, a.markers), seed)
                except Exception as e:  # noqa: BLE001 - one bad turn must not end the batch
                    stats["errors"] += 1
                    log(f"{j['id']}/{ti}: generation failed: {e!r}\n{traceback.format_exc(limit=3)}")
                    torch.cuda.empty_cache()
                    continue
                dt = time.time() - t0
                stats["gen_s"] += dt
                stats["takes"] += 1
                stats["peak_vram_gb"] = max(stats["peak_vram_gb"],
                                            round(torch.cuda.max_memory_reserved() / 2**30, 2))
                dur = len(w) / sr
                stats["audio_s"] += dur
                torch.cuda.empty_cache()
                try:
                    er, hyp = chk.score(w, sr, s)
                except Exception as e:  # noqa: BLE001
                    stats["errors"] += 1
                    log(f"{j['id']}/{ti}: whisper check failed: {e!r}")
                    er, hyp = 1.0, ""
                ok_pace = pace_ok(s, dur)
                ok_voice, vsim, vnear, vf0 = True, None, None, None
                if vchk is not None:
                    try:
                        ok_voice, vsim, vnear, vf0 = vchk.check(w, sr, role)
                    except Exception as e:  # noqa: BLE001
                        log(f"{j['id']}/{ti}: voice check failed: {e!r}")
                if take == 0 and not ok_voice:
                    stats["first_take_voice_fail"] += 1
                score = er + (0 if ok_pace else 1.0) + (0 if ok_voice else 0.5)
                log(f"{j['id']}/{ti} {role} take {take + 1}: {dur:.1f}s WER {er:.2f}"
                    f"{'' if ok_pace else ' BAD PACE'}"
                    f"{'' if ok_voice else f' WRONG VOICE (nearest {vnear}, own {vsim}, f0 {vf0})'}"
                    f" ({dt:.1f}s gen)")
                if best is None or score < best["score"]:
                    p = udir / f"{j['id']}_{ti}.wav"
                    sf.write(p, w, sr)
                    best = {"path": str(p), "role": role, "wer": round(er, 3), "score": round(score, 3),
                            "hyp": hyp, "voice_ok": ok_voice, "voice_nearest": vnear, "voice_sim": vsim,
                            "f0": vf0, "takes": take + 1, "words": len(spoken_words(s).split())}
                else:
                    best["takes"] = take + 1
                if score <= ACCEPT:
                    break
            if best is None:
                break
            if not best["voice_ok"]:
                stats["final_voice_fail"] += 1
            best_turns.append(best)
        if len(best_turns) != len(parts) or not parts:
            log(f"{j['id']}: no take for every turn")
            save()
            continue
        gap = np.zeros(int(GAP * sr), np.float32)
        segs = []
        for b in best_turns:
            segs += [sf.read(b["path"], dtype="float32")[0], gap]
        w = np.concatenate(segs[:-1])
        p = out / f"{j['id']}.wav"
        sf.write(p, w, sr)
        n = sum(b["words"] for b in best_turns)
        er = sum(b["wer"] * b["words"] for b in best_turns) / max(1, n)
        lines[j["id"]] = {"path": str(p), "duration_s": round(len(w) / sr, 3), "wer": round(er, 3),
                          "takes": max(b["takes"] for b in best_turns),
                          "score": max(b["score"] for b in best_turns),
                          "ok": all(b["score"] <= USABLE for b in best_turns),
                          "voice_ok": all(b["voice_ok"] for b in best_turns),
                          "turns": [{k: b[k] for k in ("role", "wer", "voice_ok", "voice_nearest", "f0", "takes", "hyp")}
                                    for b in best_turns]}
        save()
    save()
    log("stats", json.loads(res_path.read_text())["stats"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
