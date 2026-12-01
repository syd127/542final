"""Render frame-exact MP4 files and verify lossless sample-exact audio muxing."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

WAV_DIRS = {
    "aistpp": "data/raw/aist_music/wav/wav",
    "finedance": "data/raw/finedance/finedance/music_wav",
    "motorica": "data/raw/motorica/motorica_dance_dataset/wav",
}
VARIANTS = ("real", "ordinary", "beat_own_0.2", "beat_wrong_0.2")
LABELS = ("Real motion", "Ordinary noise", "Beat noise, own track", "Beat noise, wrong track")


def verify_video(path, ffprobe, fps, frame_count):
    raw = subprocess.check_output([ffprobe, "-v", "error", "-select_streams", "v:0",
                                   "-show_streams", "-show_frames", "-of", "json", path])
    probe = json.loads(raw)
    stream, = probe["streams"]
    frames = probe["frames"]
    time_base = Fraction(stream["time_base"])
    if (Fraction(stream["avg_frame_rate"]) != fps or len(frames) != frame_count
            or stream.get("nb_frames") != str(frame_count)
            or int(stream["duration_ts"]) * time_base != Fraction(frame_count, fps)
            or [int(frame["pts"]) * time_base for frame in frames]
            != [Fraction(i, fps) for i in range(frame_count)]):
        raise ValueError(f"Invalid frame count, duration, or video PTS: {path}")
    return dict(fps=fps, frames=frame_count, duration_seconds=frame_count / fps,
                first_pts=0, last_pts=str(Fraction(frame_count - 1, fps)))


def mux(video, wav, output, start, fps, frame_count, ffmpeg, ffprobe):
    with sf.SoundFile(wav) as reader:
        rate = reader.samplerate
        offset = round(start * rate)
        count = Fraction(frame_count, fps) * rate
        if count.denominator != 1 or offset < 0 or offset + count > len(reader):
            raise ValueError(f"Source WAV does not cover the requested sample interval: {wav}")
        reader.seek(offset)
        data = reader.read(int(count), dtype="int16", always_2d=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        cropped = Path(tmp) / "audio.wav"
        pending = Path(tmp) / "mux.mp4"
        sf.write(cropped, data, rate, subtype="PCM_16")
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", video, "-i", cropped,
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "alac", pending],
                       check=True)
        info = verify_video(pending, ffprobe, fps, frame_count)
        audio_probe = json.loads(subprocess.check_output(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_streams", "-of", "json", pending]))
        stream, = audio_probe["streams"]
        if int(stream["start_pts"]) != 0 or int(stream["duration_ts"]) * Fraction(stream["time_base"]) != Fraction(frame_count, fps):
            raise ValueError(f"Invalid audio duration or start PTS: {pending}")
        decoded = subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-i", pending,
                                           "-map", "0:a:0", "-f", "s16le", "-"])
        if decoded != data.astype("<i2", copy=False).tobytes():
            raise ValueError(f"Decoded audio differs from the source sample interval: {pending}")
        pending.replace(output)
    return info | dict(audio_start_pts=0, source_offset_seconds=str(start),
                       source_offset_samples=offset, audio_samples=len(data), audio_sample_rate=rate,
                       audio_channels=data.shape[1], decoded_pcm_matches=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("beats", type=Path)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    render = Path(__file__).resolve().parents[1] / "src/render.py"
    plans, missing, checks = [], [], []
    for dataset, directory in WAV_DIRS.items():
        sources = [args.beats / f"preview_{dataset}_{condition}.npz" for condition in VARIANTS]
        absent = [str(path) for path in sources if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue
        fields = ("start", "fps", "track", "donor_track", "sequence_id")
        metadata = []
        for path in sources:
            with np.load(path) as clip:
                if len(clip["joints"]) != 60:
                    raise ValueError(f"Expected 60 source frames: {path}")
                metadata.append(tuple(clip[k].item() for k in fields))
        start, fps, own, wrong, _ = metadata[0]
        if fps != 30 or any(row != metadata[0] for row in metadata):
            raise ValueError(f"Preview variants disagree on clip metadata: {dataset}")
        plans.append((dataset, sources, Fraction(start, fps),
                      f"{directory}/{own}.wav", f"{directory}/{wrong}.wav"))
    with TemporaryDirectory(dir=args.out, prefix="wav-") as tmp:
        names = sorted({name for plan in plans for name in plan[-2:]})
        if names:
            subprocess.run(["tar", "-xf", args.archive, "-C", tmp, "--", *names], check=False)
        for dataset, sources, start, own, wrong in plans:
            video = Path(tmp) / f"{dataset}.mp4"
            subprocess.run([sys.executable, "-I", render, *sources, "--labels", *LABELS,
                            "--seconds", "2", "--fps", "30", "--ffmpeg", args.ffmpeg, "--out", video],
                           check=True)
            for side, member in (("own", own), ("wrong", wrong)):
                audio = Path(tmp) / member
                if not audio.is_file():
                    missing.append(f"{args.archive}::{member}")
                    continue
                output = args.out / f"{dataset}_{side}.mp4"
                checks.append(dict(file=output.name, archive_member=member,
                                   **mux(video, audio, output, start, 30, 60, args.ffmpeg, args.ffprobe)))
    (args.out / "validation.json").write_text(json.dumps(dict(checks=checks, missing=missing), indent=2) + "\n")
    if missing:
        raise SystemExit("Missing preview inputs: " + ", ".join(missing))
    print(f"Verified {len(checks)} previews")


if __name__ == "__main__":
    main()
