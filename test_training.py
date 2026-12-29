"""Small CPU checks for the training and paired-evaluation release. No downloads."""

import csv
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import calc_distance_cvusa as gps
import evaluate_cvusa_paired as paired
import train


def available(*names):
    return all(find_spec(name) is not None for name in names)


class Entrypoints(unittest.TestCase):
    def test_help_without_gpu_or_dataset(self):
        for module in (gps, train, paired):
            with (
                self.subTest(name=module.__name__),
                patch.object(sys, "argv", [module.__name__, "--help"]),
            ):
                with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as result:
                    module.main()
                self.assertEqual(result.exception.code, 0)


@unittest.skipUnless(
    available("torch", "numpy", "tqdm"), "Install training dependencies for CPU checks"
)
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.name == "nt":
            # Keep the two OpenMP runtimes of some Windows Conda builds separate.
            os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
        import numpy as np
        import torch

        cls.np, cls.torch = np, torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    @unittest.skipUnless(available("sklearn"), "requires scikit-learn")
    def test_gps_cache(self):
        from sklearn.metrics import DistanceMetric

        np, torch = self.np, self.torch
        ids = np.arange(1, 151)
        coords = np.random.default_rng(123).normal(size=(150, 2)) * 45
        reference = DistanceMetric.get_metric("haversine").pairwise(coords, coords)
        np.fill_diagonal(reference, reference.max())
        indices = torch.topk(
            torch.from_numpy(reference), k=128, dim=1, largest=False
        ).indices.numpy()
        neighbours = gps.nearest(ids, coords, chunk=17)
        np.testing.assert_array_equal(neighbours, ids[indices])
        stream = io.BytesIO()
        np.savez(stream, ids=ids, neighbours=neighbours)
        stream.seek(0)
        table = train.load_gps(stream, ids.tolist())
        self.assertEqual(table[1], neighbours[0].tolist())
        stream.seek(0)
        with self.assertRaises(ValueError):
            train.load_gps(stream, ids[::-1].tolist())

    def test_ranking_and_ties(self):
        from singeo.evaluate.cvusa_and_cvact import calculate_nearest, calculate_scores

        torch = self.torch
        labels = torch.arange(150)
        query = torch.eye(150)
        gallery = query.clone()
        gallery[0, 0] = 0.0
        gallery[1, 0] = 1.0
        query[2].zero_()  # A tie does not reduce the ground-truth rank.
        scores = paired.recalls(query, gallery, labels, labels)
        self.assertAlmostEqual(scores[0], 100 * 149 / 150)
        self.assertAlmostEqual(scores[0], calculate_scores(query, gallery, labels, labels))
        self.assertEqual(scores[1:3], [100.0, 100.0])
        self.assertEqual(scores[3], scores[0])
        neighbours = calculate_nearest(query, gallery, labels, labels, 128)
        self.assertTrue(all(len(v) == 128 and k not in v for k, v in neighbours.items()))

    def test_optimizer_steps(self):
        from singeo.loss import InfoNCE
        from singeo.trainer import train_contrast_singeo
        import singeo.trainer
        from contextlib import nullcontext

        torch = self.torch

        class TinyEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5, 3)
                self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, *images):
                return tuple(self.fc(x) for x in images)

        class Batches:
            def __init__(self):
                self.dataset = SimpleNamespace()

            def __len__(self):
                return 1

            def __iter__(self):
                x = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 20
                yield x, x, x, x, torch.arange(4)

        for adaptive in (False, True):
            torch.manual_seed(42)
            model = TinyEncoder()
            batches = Batches()
            if adaptive:
                batches.dataset.curriculum = Mock()
            optimizer = torch.optim.AdamW(model.parameters())
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
            scaler = SimpleNamespace(
                scale=lambda loss: loss,
                unscale_=lambda opt: None,
                step=lambda opt: opt.step(),
                update=lambda: None,
            )
            loss = Mock(
                wraps=InfoNCE(torch.nn.CrossEntropyLoss(label_smoothing=0.1), device="cpu")
            )
            before = model.fc.weight.detach().clone()
            config = SimpleNamespace(device="cpu", verbose=False)
            with patch.object(singeo.trainer, "autocast", nullcontext):
                avg = train_contrast_singeo(
                    config, model, batches, loss, optimizer, schedule, scaler
                )
            self.assertTrue(self.np.isfinite(avg))
            self.assertFalse(torch.equal(before, model.fc.weight))
            self.assertEqual(loss.call_count, 6)
            if adaptive:
                batches.dataset.curriculum.observe.assert_called_once()

    def test_feedback_schedule(self):
        # Substitute transform constructors only. Run the actual feedback calculations.
        mocked = {
            "singeo.dataset.cvusa": SimpleNamespace(CVUSADatasetTrainSinGeo=object),
            "singeo.transforms": SimpleNamespace(
                build_satellite_dynamic_transforms=Mock(return_value=None),
                get_transforms_train_singeo_rot=Mock(return_value=[None] * 4),
            ),
        }
        with patch.dict(sys.modules, mocked):
            from cvusa_curriculum import RetrievalCurriculum

        np, torch = self.np, self.torch
        data = SimpleNamespace(
            samples=list(range(60)), train_ids=list(range(60)), shuffle_batch_size=2
        )
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            schedule = RetrievalCurriculum(
                data, (384, 384), (140, 768), (), (), 42, Path(folder) / "curriculum.csv"
            )
            schedule.observe(torch.tensor([1, 2]), torch.eye(2), torch.eye(2))
            self.assertAlmostEqual(schedule.ema[1], 0.6, places=5)
            schedule.ema[:] = np.repeat([0.55, 0.7, 0.85], 20)
            schedule.configure(4, 80)
            np.testing.assert_allclose(schedule.progress, 0.05)
            schedule.configure(40, 80)
            np.testing.assert_allclose(schedule.progress, [0.44, 0.5, 0.56], atol=1e-6)
            self.assertEqual(int((schedule.batch_groups == 3).sum()), 3)
            schedule.configure(80, 80)
            np.testing.assert_allclose(schedule.progress, 1)

    def test_training_entrypoints(self):
        # Run the CLI control flow with no image I/O or real GPU computation.
        from unittest.mock import MagicMock

        torch = self.torch
        for method in ("baseline", "adaptive"):
            modules = {
                key: Mock()
                for key in (
                    "cvusa_curriculum",
                    "singeo.dataset.cvusa",
                    "singeo.evaluate.cvusa_and_cvact",
                    "singeo.model",
                    "singeo.trainer",
                    "singeo.transforms",
                    "singeo.utils",
                    "transformers",
                )
            }
            feedback = modules["cvusa_curriculum"]
            cvusa = modules["singeo.dataset.cvusa"]

            def eval_dataset(root, split, **kwargs):
                data = MagicMock()
                data.__len__.return_value = 35532 if split == "train" else 8884
                return data

            cvusa.CVUSADatasetEval.side_effect = eval_dataset
            modules["singeo.model"].TimmModel_SinGeo.return_value.get_config.return_value = {
                "mean": (),
                "std": (),
            }
            t = modules["singeo.transforms"]
            t.get_transforms_train_singeo.return_value = (None,) * 4
            t.get_transforms_train_singeo_rot.return_value = (None,) * 4
            t.get_transforms_val.return_value = (None, None)
            t.get_dynamic_fov.return_value = 70.0
            t.get_dynamic_rotate_prob.return_value = 0.25
            scoring = modules["singeo.evaluate.cvusa_and_cvact"]
            scoring.evaluate.return_value = 80.0
            scoring.calc_sim.return_value = (75.0, {})
            step = modules["singeo.trainer"].train_contrast_singeo
            step.return_value = 1.5
            with TemporaryDirectory() as folder:
                cache = Path(folder) / "gps.npz"
                cache.touch()
                output = Path(folder) / method
                args = [
                    "train",
                    method,
                    "--output",
                    str(output),
                    "--gps",
                    str(cache),
                    "--epochs",
                    "5",
                ]
                with (
                    patch.dict(sys.modules, modules),
                    patch.object(sys, "argv", args),
                    patch.dict(os.environ, {"SIN_GEO_CONVNEXT": ""}),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda.amp, "GradScaler"),
                    patch.object(torch.optim, "AdamW"),
                    patch.object(torch.utils.data, "DataLoader"),
                    patch.object(train, "load_gps", return_value={}),
                    patch.object(torch, "save") as save,
                    redirect_stdout(io.StringIO()),
                ):
                    train.main()
                self.assertEqual(step.call_count, 5)
                self.assertEqual(scoring.evaluate.call_count, 2)
                self.assertEqual(save.call_args.args[1], output / "weights_end.pth")
                self.assertEqual(
                    feedback.RetrievalCurriculum.return_value.configure.call_count,
                    5 if method == "adaptive" else 0,
                )
                self.assertEqual(
                    cvusa.CVUSADatasetTrainSinGeo.call_count, int(method == "baseline")
                )
                self.assertEqual(feedback.FeedbackDataset.call_count, int(method == "adaptive"))

    def test_verify_flag_and_paired_loop(self):
        # Exercise the real CLI loop with synthetic predictions instead of 8,884 images.
        import singeo.trainer
        import singeo.evaluate.cvusa_and_cvact as scoring

        torch = self.torch
        model = Mock()
        model.get_config.return_value = dict(mean=(), std=())
        labels = torch.arange(8884)
        mocked = {
            "cv2": Mock(),
            "singeo.model": SimpleNamespace(TimmModel_SinGeo=Mock(return_value=model)),
            "singeo.transforms": SimpleNamespace(
                get_transforms_val=Mock(return_value=(None, None))
            ),
        }
        with TemporaryDirectory() as folder:
            weights = Path(folder) / "weights_end.pth"
            weights.touch()
            target = Path(folder) / "metrics.csv"
            argv = ["paired", str(weights), str(target), "--verify"]
            with (
                patch.dict(sys.modules, mocked),
                patch.object(sys, "argv", argv),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch, "load", return_value={}),
                patch.object(torch, "set_num_threads"),
                patch.object(paired, "cvusa_loader") as loaders,
                patch.object(singeo.trainer, "predict", return_value=(None, labels)),
                patch.object(paired, "recalls", return_value=[50.0, 70.0, 80.0, 90.0]),
                patch.object(scoring, "calculate_scores", return_value=50.0) as verify,
                redirect_stdout(io.StringIO()),
            ):
                paired.main()
                verify.assert_called_once()
                self.assertEqual(
                    [call.args[-1] for call in loaders.call_args_list],
                    [42, 42] + [41, 42, 43] * 4,
                )
                with target.open(encoding="utf8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 13)
                self.assertEqual({r["checkpoint"] for r in rows}, {"weights_end.pth"})
                argv[2] = str(Path(folder) / "mismatch.csv")
                verify.return_value = 51.0
                with self.assertRaisesRegex(RuntimeError, "disagrees"):
                    paired.main()
                self.assertFalse(Path(argv[2]).exists())


if __name__ == "__main__":
    unittest.main()
