"""CPU regression tests for fixed-checkpoint contribution evaluations."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from contribution_noise_width import METHODS, initialize
from eval_common import noise_for
from train import bridge


class NoiseWidthTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(2, 64, 3, 9)
        self.kf = torch.zeros(2, 64)
        self.kf[:, :10] = 1
        self.kf[:, 25] = 1
        self.kf[:, 63] = 1
        self.curve = torch.linspace(0.15, 1.0, 60)

    def test_all_methods_keep_noise_width_zero_at_keyframes(self):
        for method in METHODS:
            base, width = initialize(self.x, self.kf, self.curve, method)
            self.assertTrue(torch.equal(width[self.kf.bool()], torch.zeros_like(width[self.kf.bool()])))
            self.assertTrue(torch.allclose(base[self.kf.bool()], self.x[self.kf.bool()]))

    def test_albergo_mask_base_is_keyframes_plus_independent_noise(self):
        base, width = initialize(self.x, self.kf, self.curve, "binary_mask_albergo_style")
        self.assertTrue(torch.equal(base[self.kf.bool()], self.x[self.kf.bool()]))
        self.assertTrue(torch.equal(base[~self.kf.bool()], torch.zeros_like(base[~self.kf.bool()])))
        self.assertTrue(torch.equal(width[~self.kf.bool()], torch.ones_like(width[~self.kf.bool()])))

    def test_binary_interpolated_mean_matches_existing_bridge_mean(self):
        base, width = initialize(self.x, self.kf, self.curve, "binary_width_interpolated_mean")
        expected, _ = bridge(self.x, self.kf, self.curve)
        self.assertTrue(torch.equal(base, expected))
        self.assertTrue(torch.equal(width[~self.kf.bool()], torch.ones_like(width[~self.kf.bool()])))

    def test_empirical_variant_matches_existing_bridge_exactly(self):
        base, width = initialize(self.x, self.kf, self.curve, "empirical_bridge_width")
        expected_base, expected_width = bridge(self.x, self.kf, self.curve)
        self.assertTrue(torch.equal(base, expected_base))
        self.assertTrue(torch.equal(width, expected_width))

    def test_hand_ramp_uses_nearest_keyframe_distance(self):
        _, width = initialize(self.x, self.kf, self.curve, "linear_distance_ramp")
        self.assertAlmostEqual(float(width[0, 15]), (6 / 59) ** 0.5, places=6)
        self.assertAlmostEqual(float(width[0, 24]), (1 / 59) ** 0.5, places=6)

    def test_noise_draw_is_pairing_key_deterministic(self):
        batch = {"x": torch.zeros(2, 64, 3, 9)}
        first = noise_for(batch, [(4, 120), (8, 75)], 2)
        second = noise_for(batch, [(4, 120), (8, 75)], 2)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, noise_for(batch, [(4, 120), (8, 75)], 1)))

    def test_initialization_does_not_read_unknown_target_frames(self):
        altered = self.x.clone()
        altered[~self.kf.bool()] += 1000
        for method in METHODS:
            base, width = initialize(self.x, self.kf, self.curve, method)
            other_base, other_width = initialize(altered, self.kf, self.curve, method)
            self.assertTrue(torch.equal(base, other_base))
            self.assertTrue(torch.equal(width, other_width))

    def test_npss_retains_spectral_power_weighting(self):
        import numpy as np
        from contribution_noise_width_summary import aggregate_metric
        rows = [dict(sequence_id="1", npss_numerator="1", npss_weight="1"),
                dict(sequence_id="2", npss_numerator="0", npss_weight="9")]
        estimate, _, _, count = aggregate_metric(rows, "npss", np.random.default_rng(2026), 1000)
        self.assertAlmostEqual(estimate, .1)
        self.assertEqual(count, 2)


class PromptSeamTests(unittest.TestCase):
    def test_metric_uses_overlap_adjusted_join_locations(self):
        from contribution_prompt_seams import trajectory_metrics
        motion = torch.zeros(284, 2, 3)
        for boundary in (60, 116, 172, 228):
            motion[boundary:, :, 0] += 1
        metrics = trajectory_metrics(motion, [], [0, 0, 0, 0])
        self.assertEqual(metrics["output_frames"], 284)
        self.assertAlmostEqual(metrics["pose_discontinuity_cm"], 50)

    def test_dial_hit_checks_all_five_dials_without_collapsing_vector(self):
        import numpy as np
        from contribution_prompt_seams import hit_fields
        result = hit_fields(np.array([.05, .25, .75, .95, .5]),
                            dict(energy=0, travel=1, level=2, reach=3, updown=1))
        self.assertEqual([result["hit_" + d] for d in
                          ("energy", "travel", "level", "reach", "updown")],
                         [1, 1, 1, 1, 0])

    def test_heterogeneous_csv_rows_keep_seam_columns(self):
        import tempfile
        import csv
        from contribution_prompt_seams import write_csv
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.csv"
            write_csv(path, [dict(stage=0), dict(stage=1, seam=2)])
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[1]["seam"], "2")

    def test_rotation_crossfade_preserves_rotations_and_interpolates_root(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from dataset import rotation_6d_to_matrix
        from contribution_prompt_seams import rotation_crossfade
        left = torch.zeros(1, 4, 2, 9)
        right = left.clone()
        identity = torch.eye(3)[:2].reshape(6)
        quarter_turn = torch.tensor(Rotation.from_euler("z", 90, degrees=True).as_matrix(),
                                    dtype=torch.float32)[:2].reshape(6)
        left[..., :6] = identity
        right[..., :6] = quarter_turn
        right[:, :, 0, 6] = 3
        stats = dict(rot_mean=torch.zeros(6), rot_std=torch.ones(6))
        result = rotation_crossfade(left, right, stats)
        self.assertTrue(torch.equal(result[:, 0], left[:, 0]))
        self.assertTrue(torch.equal(result[:, -1], right[:, -1]))
        self.assertTrue(torch.allclose(result[0, :, 0, 6], torch.arange(4).float()))
        matrices = rotation_6d_to_matrix(result[..., :6])
        self.assertTrue(torch.allclose(matrices @ matrices.transpose(-1, -2),
                                       torch.eye(3).expand_as(matrices), atol=1e-6))
        self.assertTrue(torch.allclose(torch.linalg.det(matrices), torch.ones(1, 4, 2), atol=1e-6))


class TemporalControlTests(unittest.TestCase):
    def test_exact_coupled_shift_has_zero_residual(self):
        import numpy as np
        from contribution_temporal_shift import residual
        torch.manual_seed(51)
        base = torch.randn(2, 60, 3, 9)
        independent = torch.randn_like(base)
        for shift in (15, 30):
            for interior in (False, True):
                numerator, denominator, error, frames = residual(
                    base.roll(shift, 1), base, independent, torch.ones(2, 3), shift, interior)
                self.assertTrue(np.array_equal(numerator, np.zeros(2)))
                self.assertTrue(np.array_equal(error, np.zeros(2)))
                self.assertTrue((denominator > 0).all())
                self.assertEqual(frames, 60 - shift - 12 if interior else 60)

    def test_zero_reference_difference_is_missing(self):
        import numpy as np
        from contribution_temporal_shift import residual
        base = torch.zeros(1, 60, 2, 9)
        _, _, error, _ = residual(base, base, base, torch.ones(1, 2), 15)
        self.assertTrue(np.isnan(error).all())

    def test_position_hook_restores_even_on_failure(self):
        from types import SimpleNamespace
        from model import SkeletonEmbed
        from contribution_temporal_shift import shifted_positions
        skel = SkeletonEmbed(8, 3, 60)
        model = SimpleNamespace(skel=skel)
        ids, offsets = torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 2, 3)
        expected = skel(ids, offsets, 60).detach()
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            with shifted_positions(model, 15):
                self.assertTrue(torch.equal(skel(ids, offsets, 60), expected.roll(15, 1)))
                raise RuntimeError("synthetic failure")
        self.assertTrue(torch.equal(skel(ids, offsets, 60), expected))


class StatisticalPipelineTests(unittest.TestCase):
    def test_width_summary_end_to_end_pairing_and_diversity(self):
        import csv
        import tempfile
        import numpy as np
        from unittest.mock import patch
        from contribution_noise_width_summary import main, METHODS, METRICS
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, div = [], []
            for seq in (1, 2):
                for method_index, method in enumerate(METHODS):
                    common = dict(sequence_id=seq, start=0, gap=5, method=method,
                                  checkpoint_sha256="ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445")
                    div.append(common | dict(diversity_cm=method_index + seq))
                    for seed in (0, 1, 2):
                        scores = {metric: float(method_index + seq) for metric in METRICS}
                        rows.append(common | scores | dict(seed=seed, npss_numerator=method_index + seq,
                                                           npss_weight=seq * 10))
            for name, values in (("metrics.csv", rows), ("assignment.csv", rows), ("diversity.csv", div)):
                with (root / name).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(values[0]))
                    writer.writeheader()
                    writer.writerows(values)
            argv = ["summary", "--metrics", str(root / "metrics.csv"),
                    "--diversity", str(root / "diversity.csv"),
                    "--assignment", str(root / "assignment.csv"),
                    "--expected-rows", "24", "--out", str(root / "result")]
            with patch.object(sys, "argv", argv):
                main()
            with (root / "result/noise_width_paired.csv").open() as handle:
                results = list(csv.DictReader(handle))
            diversity = [r for r in results if r["metric"] == "diversity_cm"
                         and r["method"] == METHODS[0]][0]
            self.assertAlmostEqual(float(diversity["paired_difference"]), -3)
            self.assertEqual(int(diversity["n_pairs"]), 2)
            npss = [r for r in results if r["metric"] == "npss"
                    and r["method"] == METHODS[0]][0]
            self.assertAlmostEqual(float(npss["paired_difference"]), -.2)

    def test_temporal_summary_pairs_scopes_and_controls(self):
        import csv
        import tempfile
        import json
        from unittest.mock import patch
        from contribution_temporal_summary import main
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, residuals = [], []
            for sequence in range(2):
                for seed in range(3):
                    for family in ("ordinary", "beat_own_0.2"):
                        conditions = ("coupled",) if family == "ordinary" else ("noise_only", "phase_only", "coupled", "position_aligned")
                        for shift in (15, 30):
                            for condition in conditions:
                                row = dict(sequence_id=sequence, track=f"track{sequence}", start=0,
                                           family=family, condition=condition, shift=shift, seed=seed,
                                           donor_fallback="matched", n_windows=1,
                                           bounce_own_minus_wrong=.1 * sequence,
                                           foot_own_minus_wrong=.2, body_own_minus_wrong=.1,
                                           accel_ratio=1., accel_cm_per_frame2=.2)
                                rows.append(row)
                                for support in ("circular_all", "nonwrapped_interior"):
                                    for scope in ("all_rotations", "articulation_rotations"):
                                        error = 0.0 if condition == "position_aligned" else .8 + .1 * sequence
                                        residuals.append(row | dict(support=support, feature_scope=scope,
                                                                    equivariance_error=error, denominator=1))
            for name, values in (("temporal_metrics.csv", rows), ("temporal_residuals.csv", residuals)):
                with (root / name).open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(values[0]))
                    writer.writeheader()
                    writer.writerows(values)
            (root / "metadata.json").write_text(json.dumps(dict(
                expected_metric_rows=len(rows), expected_residual_rows=len(residuals),
                source_run="synthetic_test_only", smoke=True)))
            with patch.object(sys, "argv", ["summary", "--run", str(root), "--out", str(root / "out")]):
                main()
            with (root / "out/temporal_paired.csv").open() as handle:
                paired = list(csv.DictReader(handle))
            selected = [r for r in paired if r["metric"] == "equivariance_error"
                        and r["support"] == "nonwrapped_interior"
                        and r["feature_scope"] == "articulation_rotations"
                        and r["shift"] == "15" and r["bootstrap_unit"] == "sequence_id"]
            self.assertEqual(len(selected), 1)
            self.assertAlmostEqual(float(selected[0]["paired_difference"]), -.85)
            self.assertEqual(int(selected[0]["n_valid_pairs"]), 6)


class CircularBoundaryTests(unittest.TestCase):
    def test_wrap_jump_is_excluded_from_acceleration_and_lock(self):
        import numpy as np
        from contribution_temporal_boundary import boundary_score
        joints = np.zeros((10, 60, 3, 3), dtype=np.float32)
        joints[:, 30:] = 1000
        audio = np.zeros((10, 60, 39), dtype=np.float32)
        audio[:, (15, 45), 34] = 1
        result = boundary_score(joints, joints, np.zeros((10, 4), dtype=int),
                                dict(own=audio, wrong=audio), 30)
        self.assertEqual(result["accel_cm_per_frame2"], 0)
        self.assertEqual(result["bounce_lock_own"], 0)
        self.assertEqual(result["valid_beats_own"], 20)
        self.assertEqual(result["acceleration_centers_per_window"], 56)

    def test_primary_support_excludes_wrapped_prefix(self):
        import numpy as np
        from contribution_temporal_boundary import boundary_score
        joints = np.zeros((1, 60, 3, 3), dtype=np.float64)
        joints[:, :30, :, 0] = np.arange(30)[None, :, None] ** 2
        audio = np.zeros((1, 60, 39))
        score = boundary_score(joints, joints, np.zeros((1, 4), dtype=int),
                               dict(own=audio, wrong=audio), 30, "unwrapped_suffix")
        self.assertEqual(score["accel_cm_per_frame2"], 0)
        self.assertEqual(score["acceleration_centers_per_window"], 28)
        self.assertEqual(score["segment_lengths"], "30")
        self.assertTrue(np.isnan(score["bounce_own_minus_wrong"]))

    def test_one_track_has_no_bootstrap_interval(self):
        import numpy as np
        from contribution_temporal_summary import cluster
        result = cluster([({"track": "shared"}, .2),
                          ({"track": "shared"}, .4)], "track", 1000,
                         np.random.default_rng(2026))
        self.assertAlmostEqual(result[0], .3)
        self.assertTrue(np.isnan(result[1]))
        self.assertTrue(np.isnan(result[2]))
        self.assertEqual(result[3], 1)

    def test_quadratic_acceleration_survives_segment_scoring(self):
        import numpy as np
        from contribution_temporal_boundary import boundary_score
        joints = np.zeros((1, 60, 3, 3), dtype=np.float64)
        for begin in (0, 30):
            joints[:, begin:begin + 30, :, 0] = np.arange(30)[None, :, None] ** 2
        audio = np.zeros((1, 60, 39))
        result = boundary_score(joints, joints, np.zeros((1, 4), dtype=int),
                                dict(own=audio, wrong=audio), 30)
        self.assertAlmostEqual(result["accel_cm_per_frame2"], 200)
        self.assertAlmostEqual(result["accel_ratio"], 1)
        self.assertTrue(np.isnan(result["bounce_lock_own"]))


if __name__ == "__main__":
    unittest.main()
