"""CPU regression tests for retrieval, samplers, donors, statistics, and media."""
from pathlib import Path
from fractions import Fraction
import csv
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import soundfile as sf
import torch

from eval_beats import track_signature
from eval_common import check_sampler, position_metrics
from eval_cpu_audit import effect, spectrum
from eval_donors import motion_donors, transfer_targets
from eval_motion import spectral_scores
from eval_preview import mux, verify_video
from eval_prompt import retrieval_plan
from eval_retrieval import TextRetrieval, TrainingCaption


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.bank = TextRetrieval(
            [TrainingCaption("walking, low", 5, 0, 0),
             TrainingCaption("walking, high", 4, 10, 1),
             TrainingCaption("walking, high", 4, 2, 2),
             TrainingCaption("running", 3, 0, 3)], {"level": ("low", "high")})

    def test_retrieval_ignores_query_metadata(self):
        def retrieve(query):
            return self.bank.query(query["caption"])
        anchor = dict(caption="walking, high", query_id=1, gt_dials=[.9, .2], hidden_bins=[4, 1])
        perturbed = anchor | dict(query_id=100, gt_dials=[.1, .7], hidden_bins=[1, 4])
        self.assertEqual(retrieve(anchor), retrieve(perturbed))
        self.assertEqual(retrieve(anchor)[0].row, 2)
        with self.assertRaises(TypeError):
            self.bank.query(anchor["caption"], anchor["query_id"])

    def test_retrieval_manifest_ignores_extra_reference_metadata(self):
        test = dict(split="test", dataset="held")
        train = dict(split="train", dataset="training")
        context = SimpleNamespace(retrieval_bank=lambda: self.bank, index={(0, 0): 0, (1, 5): 1},
                                  ev=SimpleNamespace(args=SimpleNamespace(split="test"),
                                                     store=SimpleNamespace(seqs=[test, test, train, train, train])))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.csv"
            fields = dict(condition="real", caption="walking, high", sequence_id=0, start=0,
                          gt_dials="0.3,0.9", hidden_bins="1,4")
            def plan(row):
                with path.open("w") as handle:
                    writer = csv.DictWriter(handle, fieldnames=row)
                    writer.writeheader()
                    writer.writerow(row)
                return retrieval_plan(context, path, [0, 1, 2])
            first = plan(fields)
            second = plan(fields | dict(sequence_id=1, start=5, gt_dials="0.9,0.2", hidden_bins="4,0"))
            self.assertEqual(len(first), 3)
            for a, b in zip(first, second):
                for key in ("donor_sequence_id", "donor_start", "donor_split", "match_rule", "seed"):
                    self.assertEqual(a[key], b[key])

    def test_retrieval_missing_unknown_and_conflicting_words(self):
        self.assertEqual(self.bank.query("walking")[0].row, 2)
        self.assertEqual(self.bank.query("walking backward, high")[1], "action_overlap")
        self.assertEqual(self.bank.query("teleporting")[1], "no_action_match")
        self.assertEqual(self.bank.query("walking, low, high")[0].row, 0)

    def test_seeded_donors_and_target_exclusions(self):
        items = [(i, start) for i in range(8) for start in (0, 15)]
        entries = [dict(split="test", music=str(i % 3), label=str(i % 2)) for i in range(8)]
        a, audit = motion_donors(items, entries, 101)
        b, _ = motion_donors(items, entries, 202)
        self.assertEqual((a, audit), motion_donors(items, entries, 101))
        self.assertNotEqual(a, b)
        target = transfer_targets(items, items, [a, b])
        for s, t, d1, d2, fields in zip(items, target, a, b, audit):
            self.assertNotEqual(s[0], d1[0])
            self.assertNotIn(t[0], {s[0], d1[0], d2[0]})
            self.assertEqual(fields["donor_uses"], 2)
            self.assertEqual(fields["donor_same_label"], int(entries[s[0]]["label"] == entries[d1[0]]["label"]))
        with self.assertRaises(ValueError):
            transfer_targets(items[:1], items[:1], [a])

    def test_sampler_compatibility(self):
        check_sampler(True, "bridge")
        check_sampler(False, "slerp")
        for mode in ("condition", "pin", "guide", "dno"):
            with self.assertRaisesRegex(ValueError, "gaussian-diagnostic"):
                check_sampler(True, mode)
            check_sampler(True, mode, True)
            check_sampler(False, mode)
        with self.assertRaisesRegex(ValueError, "bridge checkpoint"):
            check_sampler(False, "bridge", True)

    def test_absolute_acceleration_and_landing(self):
        j = torch.arange(6).float().square().reshape(1, 6, 1, 1).expand(-1, -1, -1, 3)
        mask = torch.tensor([[1., 0., 0., 0., 0., 1.]])
        batch = dict(jmask=torch.ones(1, 1), feet=torch.zeros(1, 4, dtype=torch.long),
                     contacts=torch.ones(1, 6, 4))
        scores = position_metrics(j, j, batch, mask)
        self.assertAlmostEqual(scores["accel_cm_per_frame2"][0], 200 * np.sqrt(3), places=4)
        self.assertEqual(scores["key_cm"][0], 0)
        self.assertEqual(scores["seam_ratio"][0], 1)

    def test_paired_bootstrap_drops_missing_and_unmatched_rows(self):
        rows = []
        for seq in (1, 2, 3):
            for label, lock in (("own", 2 * seq), ("wrong", seq if seq < 3 else np.nan)):
                rows.append(dict(condition=label, sequence_id=str(seq), start="0", seed="0",
                                 track="a" if seq != 2 else "b", donor_track="c", n_windows="5",
                                 bounce_lock_own=str(lock)))
        rows[-1]["start"] = "15"
        r = effect(rows, "own", "wrong", "bounce", "track")
        self.assertEqual((r["estimate"], r["n_pairs"], r["n_units"]), (1.5, 2, 2))
        with self.assertRaises(ValueError):
            effect(rows + rows[:1], "own", "wrong", "bounce", "track")

    def test_track_signature_and_spectrum(self):
        from eval_beats import BEAT
        a = np.zeros((2, 60, 39))
        a.reshape(120, 39)[np.arange(15, 120, 15), BEAT] = 1
        self.assertEqual(track_signature(a), (120, 6))
        j = np.zeros((60, 2, 3))
        j[:, 1, 1] = np.sin(np.arange(60)*np.pi/5)
        np.testing.assert_allclose(spectrum(j), spectrum(4*j + 2))
        self.assertAlmostEqual(spectrum(j).sum(), 1)
        motion = torch.from_numpy(j[None])
        scores = spectral_scores(motion, motion, {"jmask": torch.ones(1, 2)})
        self.assertAlmostEqual(scores[0], 0)

    def test_media_marker_offset_pts_and_last_frame(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg and FFprobe are required")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, audio, merged = (root / p for p in ("video.mp4", "audio.wav", "merged.mp4"))
            frames = np.zeros((60, 16, 16, 3), np.uint8)
            frames[0] = [255, 0, 0]
            frames[59] = [0, 255, 0]
            subprocess.run([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", "16x16", "-r", "30", "-i", "-", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-threads", "1", video],
                           input=frames.tobytes(), check=True)
            waveform = np.zeros(144000, np.int16)
            waveform[16000], waveform[111999] = 16000, -16000
            sf.write(audio, waveform, 48000, subtype="PCM_16")
            info = mux(video, audio, merged, Fraction(10, 30), 30, 60, ffmpeg, ffprobe)
            self.assertEqual((info["source_offset_samples"], info["last_pts"]), (16000, "59/30"))
            self.assertEqual(info["audio_samples"], 96000)
            self.assertTrue(info["decoded_pcm_matches"])
            with self.assertRaises(ValueError):
                verify_video(merged, ffprobe, 30, 59)
            decoded = np.frombuffer(subprocess.check_output(
                [ffmpeg, "-v", "error", "-i", merged, "-map", "0:v:0", "-pix_fmt", "rgb24",
                 "-threads", "1", "-f", "rawvideo", "-"]), dtype=np.uint8).reshape(frames.shape)
            self.assertGreater(decoded[0, :, :, 0].mean(), 200)
            self.assertGreater(decoded[-1, :, :, 1].mean(), 200)
