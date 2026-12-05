"""Small generated fixtures; no project data or network access required."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from shapely.geometry import Polygon, Point, LineString, mapping
from geopoly.model import PolygonModel, load_model
from geopoly.data import collate
from geopoly.losses import training_loss
from geopoly.evaluate import evaluate
from geopoly.features import boundary_fourier, polygon_fourier
from geopoly.prepare import load_geometry, validate
from geopoly.device import resolve_device, move_batch, portable_state


def sample(hole=False, multiple=False):
    outer = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    target = (
        Polygon(outer.exterior, [[(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)]])
        if hole
        else outer
    )
    n = 2 if multiple else 1
    variants = [
        dict(
            text_hidden=torch.zeros(5, 768),
            text_reference_ids=torch.tensor([0, 1, 1, n, 0]),
            identities=list(range(1, n + 1)),
        )
    ]
    if multiple:
        variants.append(dict(variants[0], identities=[2, 1]))
    return dict(
        id="generated",
        nrefs=n,
        xy=torch.tensor([[0.2, 0.3], [0.7, 0.8]])[:n],
        types=torch.ones(n, dtype=torch.long),
        refids=torch.arange(1, n + 1),
        components=torch.ones(n, dtype=torch.long),
        positions=torch.zeros(n, dtype=torch.long),
        fourier=torch.zeros(0, 210, dtype=torch.complex64),
        ftrefs=torch.zeros(0, dtype=torch.long),
        ftweights=torch.zeros(0),
        scale_features=torch.zeros(3),
        variants=variants,
        reference_geometries=[mapping(Point(0.2, 0.3)), mapping(Point(0.7, 0.8))][:n],
        origin=[0.5, 0.5],
        scale=1.0,
        target_geometry=mapping(target),
    )


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        cls.model = PolygonModel(-1.0)

    def test_device_selection_and_portable_state(self):
        self.assertEqual(resolve_device("cpu").type, "cpu")
        self.assertTrue(all(v.device.type == "cpu" for v in portable_state(self.model).values()))
        with self.assertRaises(ValueError):
            resolve_device("meta")
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware required")
    def test_cuda_forward_backward_and_cpu_checkpoint(self):
        cpu = PolygonModel(-1.0).eval()
        gpu = PolygonModel(-1.0).cuda().eval()
        gpu.load_state_dict(cpu.state_dict())
        rows = [sample(), sample(hole=True, multiple=True)]
        batch = collate(rows)
        with torch.no_grad():
            expected = cpu(batch)
            actual = gpu(move_batch(batch, "cuda"))
        for key in expected:
            self.assertTrue(torch.allclose(expected[key], actual[key].cpu(), atol=2e-4, rtol=2e-4), key)
        gpu.train()
        loss = training_loss(gpu(move_batch(batch, "cuda")), move_batch(batch, "cuda"))["total"]
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.pt"
            torch.save(dict(state=portable_state(gpu), initial_log_size=-1.0), path)
            restored, _ = load_model(path)
            self.assertTrue(all(v.device.type == "cpu" for v in restored.state_dict().values()))
            with torch.no_grad():
                expected = gpu.generate(move_batch(batch, "cuda"))
                actual = restored.generate(batch)
            self.assertTrue(torch.allclose(expected["outer_xy"].cpu(), actual["outer_xy"], atol=2e-4, rtol=2e-4))

    def test_synthetic_filter_policy(self):
        polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        record = dict(id="same-region", description="TARGET is within LOCATION_1",
                      references=[dict(id="LOCATION_1", geometry=mapping(polygon))],
                      target=mapping(polygon))
        config = json.loads((Path(__file__).parents[1] / "configs/baseline.json").read_text())
        class Tokenizer:
            def __call__(self, text):
                return {"input_ids": text.split()}
        with self.assertRaisesRegex(ValueError, "target_equals_reference"):
            validate(record, [polygon], polygon, config, Tokenizer())
        config.update(allow_target_equals_reference=True, check_target_representation=False)
        validate(record, [polygon], polygon, config, Tokenizer())

    def test_direct_geojson_inputs_and_large_geometry(self):
        angles = np.linspace(0, 2 * np.pi, 50001)
        polygon = Polygon(np.column_stack([np.cos(angles), np.sin(angles)]))
        self.assertGreater(len(polygon.exterior.coords), 50000)
        refs = [Point(0, 0), LineString([(-1, 0), (1, 0)]), polygon]
        target = Polygon([(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)])
        record = dict(
            id="generated-large",
            description="TARGET is near LOCATION_1 between LOCATION_2 and LOCATION_3",
            references=[dict(id=f"LOCATION_{i+1}", geometry=mapping(g)) for i, g in enumerate(refs)],
            target=mapping(target),
        )
        loaded, actual = load_geometry(record)
        self.assertEqual([g.geom_type for g in loaded], ["Point", "LineString", "Polygon"])
        self.assertTrue(all(a.equals_exact(b, 0) for a, b in zip(refs, loaded)))
        config = json.loads((Path(__file__).parents[1] / "configs/baseline.json").read_text())
        class Tokenizer:
            def __call__(self, text):
                return {"input_ids": text.split()}
        text, labels = validate(record, loaded, actual, config, Tokenizer())
        self.assertEqual(labels, ["LOCATION_1", "LOCATION_2", "LOCATION_3"])
        self.assertEqual(text, record["description"])
        record.pop("target")
        self.assertIsNone(load_geometry(record)[1])
        validate(record, loaded, None, config, Tokenizer(), inference=True)

    def test_target_free_prediction_and_padding(self):
        rows = [sample(), sample(multiple=True)]
        b = collate(rows)
        unlabeled = copy.deepcopy(rows)
        for row in unlabeled:
            row["target_geometry"] = None
        clean = collate(unlabeled, targets=False)
        with torch.no_grad():
            self.model.eval()
            a = self.model.generate(b)
            c = self.model.generate(clean)
            self.assertTrue(all(torch.equal(a[k], c[k]) for k in a))
            single = self.model.generate(collate(rows[:1], targets=False))
            self.assertLess(max((a[k][0] - single[k][0]).abs().max().item() for k in a), 3e-5)

    def test_reference_identity_mapping(self):
        row = sample(multiple=True)
        original = collate([row], targets=False)
        changed = dict(row, variants=[row["variants"][1]])
        swapped = collate([changed], targets=False)
        self.assertTrue(torch.equal(original["xy"], swapped["xy"]))
        self.assertTrue(
            torch.equal(original["reference_centers"][0, 0], swapped["reference_centers"][0, 1])
        )
        self.assertEqual(swapped["refids"][0, 0].item(), 2)

    def test_loss_backward_and_checkpoint_roundtrip(self):
        b = collate([sample(), sample(hole=True, multiple=True)])
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        loss = training_loss(self.model(b), b)["total"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None)
        )
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "checkpoint.pt"
            torch.save(dict(state=self.model.state_dict(), initial_log_size=-1.0), p)
            restored, _ = load_model(p)
            with torch.no_grad():
                a = self.model.generate(b)
                c = restored.generate(b)
            self.assertTrue(all(torch.equal(a[k], c[k]) for k in a))

    def test_invalid_prediction_scores_zero(self):
        class InvalidModel:
            def eval(self):
                return self

            def generate(self, batch):
                bowtie = torch.tensor(
                    [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float64
                ).repeat(8, 1)
                return dict(
                    outer_xy=bowtie[None], hole_xy=bowtie[None], hole_logit=torch.tensor([-100.0])
                )

        result = evaluate(InvalidModel(), [sample()])
        self.assertEqual(result["overall"]["valid_rate"], 0.0)
        self.assertEqual(result["overall"]["mean_iou"], 0.0)

    def test_fourier_fallback_matches_regular_path(self):
        g = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        encoder = self.model.geometry.ft_encoder
        regular = polygon_fourier(g, encoder)
        fallback = boundary_fourier(g, np.array([0.5, 0.5]), 1.0, encoder)
        self.assertTrue(torch.allclose(regular, fallback, atol=2e-4, rtol=2e-4))


if __name__ == "__main__":
    unittest.main()
