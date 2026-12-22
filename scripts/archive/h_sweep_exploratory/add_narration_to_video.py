"""Generate clear neural voiceover (edge-tts) for each of the 4 scenes and mux with
jacobian_contraction_explainer_v2.mp4 (time-aligned per scene) into
paper/figures/compare/jacobian_contraction_narrated.mp4.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts

REPO = Path(__file__).resolve().parents[2]
IN_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_explainer_v2.mp4"
OUT_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_narrated.mp4"
TMP_DIR = Path(r"C:\Users\tmold\.gemini\antigravity\brain\19a837ea-82db-4d0f-9c34-aec614fa02cf\scratch\narration")

VOICE = "en-US-AndrewNeural"
# Original scene start/end times in v2.mp4 (durations: 9, 9, 10, 12 -> 40s)
ORIG_BOUNDS = [(0.0, 9.0), (9.0, 18.0), (18.0, 28.0), (28.0, 40.0)]

SCRIPTS = [
    (
        "Suppose two different past words, like cat and plum, leave a small difference delta in your "
        "RNN's hidden state. When the next letter arrives, that difference gets multiplied by a matrix "
        "called the local Jacobian, J t. Its norm is simply the maximum stretch factor. When it's "
        "greater than one, past differences survive or grow. When it's less than one, that's "
        "contraction: every past difference is forced to shrink toward zero."
    ),
    (
        "How does a plain Elman RNN do this without any explicit reset gate? Look at the term one "
        "minus h squared in front of W h h. That's the slope of the tanh curve. When a hidden unit "
        "stays near zero, the slope is one, so the gate is wide open and recurrent memory flows right "
        "through. But when the unit slams into saturation near plus or minus one, the slope drops to "
        "zero, shutting off incoming recurrent signals like a homemade reset gate."
    ),
    (
        "Now watch twenty-four different previous-word histories pass through a tight-capacity RNN. "
        "On the left, during a within-word step, the Jacobian norm is nearly three, so the points "
        "stay spread apart and the network remembers which letters came earlier in the word. "
        "On the right, at the last letter of a word, the Jacobian drops below one, and the whole "
        "cloud implodes onto the shared boundary hub, wiping out which word just finished."
    ),
    (
        "And this is what we actually see across all two thousand two hundred trained networks in "
        "Figure five I. As capacity gets tight past D F A over H equals one, within-word and "
        "word-start Jacobians keep climbing up toward three. Only the word-end boundary plunges in "
        "the opposite direction, crossing below one all the way down to zero point four five. "
        "Under tight capacity, gradient descent literally invents a reset gate at every word boundary."
    ),
]


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    ])
    return float(json.loads(out)["format"]["duration"])


async def synth_all():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, text in enumerate(SCRIPTS, 1):
        p = TMP_DIR / f"scene_{i}.mp3"
        comm = edge_tts.Communicate(text, VOICE, rate="+4%")
        await comm.save(str(p))
        paths.append(p)
        print(f"Synthesized scene {i}: {probe_duration(p):.2f}s", flush=True)
    return paths


def main():
    audio_paths = asyncio.run(synth_all())
    pad = 0.65  # clean pause between scenes

    # Build a single ffmpeg filtergraph that trims each video scene, stretches its PTS to match
    # (audio_dur + pad), pads each audio clip with silence to (audio_dur + pad), and concatenates!
    inputs = ["-i", str(IN_MP4)]
    for ap in audio_paths:
        inputs += ["-i", str(ap)]

    v_filters = []
    a_filters = []
    v_labels = []
    a_labels = []
    total_dur = 0.0
    for i, ((t0, t1), ap) in enumerate(zip(ORIG_BOUNDS, audio_paths)):
        orig_dur = t1 - t0
        adur = probe_duration(ap)
        target_dur = adur + pad
        total_dur += target_dur
        scale = target_dur / orig_dur
        v_filters.append(
            f"[0:v]trim=start={t0}:end={t1},setpts=(PTS-STARTPTS)*{scale:.6f},fps=30[v{i}]"
        )
        a_filters.append(
            f"[{i + 1}:a]aresample=44100,apad=pad_dur={pad:.3f},atrim=0:{target_dur:.3f},asetpts=PTS-STARTPTS[a{i}]"
        )
        v_labels.append(f"[v{i}]")
        a_labels.append(f"[a{i}]")

    n = len(SCRIPTS)
    fc = (
        ";".join(v_filters + a_filters)
        + f";{''.join(v_labels)}concat=n={n}:v=1:a=0[vout]"
        + f";{''.join(a_labels)}concat=n={n}:v=0:a=1[aout]"
    )

    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    print(f"Muxing synced narrated video ({total_dur:.1f}s) -> {OUT_MP4}...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
