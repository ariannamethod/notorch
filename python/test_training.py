"""Restart an AdamW or Classic Chuck training run in a fresh process."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from notorch import Notorch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from train_llama import Llama

FIRST = [2, 7, 5, 12, 7, 6, 32, 13, 2]
SECOND = [5, 1, 23, 6, 9, 8, 7, 2, 4]


def chuck_step(model):
    t = model.tape
    losses = []
    for tokens in (FIRST, SECOND):
        loss = t.cross_entropy(model.forward(tokens[:-1]), tokens[1:])
        losses.append(t.values(loss)[0])
        t.backward(loss)
        t.accumulate()
    mean = t.average_gradients()
    assert mean == sum(losses) / len(losses)
    norm = t.clip_grad_norm()
    assert math.isfinite(norm)
    t.chuck(0.001)
    t.zero_grad()
    return mean


def resume(src, dst, optimizer="adamw"):
    with Notorch().training(seed=1234) as t:
        model = Llama(t)
        t.load(src)
        print(chuck_step(model) if optimizer == "chuck" else model.step(SECOND, optimizer="adamw"))
        t.save(dst)


class TrainingTest(unittest.TestCase):
    def test_llama_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            first, live, resumed = (Path(directory) / s for s in ("first", "live", "resumed"))
            with Notorch().training(seed=42) as t:
                model = Llama(t)
                before = t.values(model.output)
                logits = model.forward(FIRST[:-1])
                loss = t.cross_entropy(logits, FIRST[1:])
                self.assertAlmostEqual(t.values(loss)[0], 4.4572473, delta=0.0001)
                t.backward(loss)
                for name, p in model.params.items():
                    g = t.values(p, grad=True)
                    self.assertTrue(all(map(math.isfinite, g)) and any(g), name)
                t.adamw(0.001, weight_decay=0.01)
                self.assertNotEqual(before, t.values(model.output))
                t.save(first)
                t.zero_grad()
                with self.assertRaises(ValueError):
                    t.values(logits)
                next_loss = model.step(SECOND, optimizer="adamw")
                t.save(live)

            result = subprocess.check_output(
                [sys.executable, "-S", __file__, "resume", first, resumed], text=True)
            self.assertEqual(float(result), next_loss)
            with zipfile.ZipFile(live) as a, zipfile.ZipFile(resumed) as b:
                self.assertEqual(len(a.namelist()), 1 + 3 * len(model.params))
                self.assertEqual(a.namelist(), b.namelist())
                for key in a.namelist():
                    self.assertEqual(a.read(key), b.read(key), key)

            with Notorch().training() as t:
                Llama(t, layers=1)
                with self.assertRaises(ValueError):
                    t.load(first)

    def test_chuck_first_adaptive_step(self):
        with tempfile.TemporaryDirectory() as directory:
            step7, live, resumed, bad = (Path(directory) / s for s in ("step7", "live", "resumed", "bad"))
            with Notorch().training(seed=42) as t:
                model = Llama(t)
                for _ in range(7):
                    chuck_step(model)
                t.save(step7)
                next_loss = chuck_step(model)
                t.save(live)
            result = subprocess.check_output(
                [sys.executable, "-S", __file__, "resume", step7, resumed, "chuck"], text=True)
            self.assertEqual(float(result), next_loss)
            with zipfile.ZipFile(live) as a, zipfile.ZipFile(resumed) as b:
                self.assertIn("chuck.bin", a.namelist())
                self.assertEqual(a.namelist(), b.namelist())
                self.assertEqual(json.loads(a.read("state.json"))["steps"], [8] * len(model.params))
                for key in a.namelist():
                    self.assertEqual(a.read(key), b.read(key), key)

            # A checkpoint with the correct sizes and CRC but invalid state
            # must leave the fresh model available for a valid retry.
            with zipfile.ZipFile(step7) as a, zipfile.ZipFile(bad, "w") as b:
                for key in a.namelist():
                    data = a.read(key)
                    b.writestr(key, bytes(len(data)) if key == "chuck.bin" else data)
            with Notorch().training(seed=65) as t:
                model = Llama(t)
                initial = t.values(model.output)
                with self.assertRaises(ValueError):
                    t.load(bad)
                self.assertEqual(initial, t.values(model.output))
                t.load(step7)
                self.assertEqual(chuck_step(model), next_loss)
                loss = t.cross_entropy(model.forward(FIRST[:-1]), FIRST[1:])
                t.backward(loss)
                with self.assertRaises(RuntimeError):
                    t.adamw(0.001)
                t.accumulate()
                with self.assertRaises(RuntimeError):
                    t.save(bad)

    def test_interrupted_save_preserves_previous_step(self):
        with tempfile.TemporaryDirectory() as directory, Notorch().training(seed=42) as t:
            path = Path(directory) / "checkpoint"
            model = Llama(t)
            model.step(FIRST)
            t.save(path)
            original = path.read_bytes()
            model.step(SECOND)
            with patch.object(t, "_buffer", side_effect=OSError("simulated write failure")):
                with self.assertRaises(OSError):
                    t.save(path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(directory).iterdir()), [path])
            t.save(path)
            self.assertNotEqual(path.read_bytes(), original)

    def test_lifetime_and_bad_inputs(self):
        nt = Notorch()
        with nt.training(seed=1) as t:
            p = t.parameter("weight", 8, 4)
            with self.assertRaises(RuntimeError):
                with Notorch().training():
                    self.fail("two trainers share one tape")
            for invalid in ([], [-1], [8], [2**32]):
                with self.assertRaises(ValueError):
                    t.embedding(p, invalid)
            x = t.embedding(p, [1, 3])
            with self.assertRaises(ValueError):
                t.rope_neox(x, 3)
            with self.assertRaises(ValueError):
                t.cross_entropy(x, [1])
            with self.assertRaises(RuntimeError):
                t.adamw(0.001)
            t.zero_grad()
            y = t.embedding(p, [2, 4])
            with self.assertRaises(ValueError):
                t.add(x, y)
        with self.assertRaises(RuntimeError):
            t.values(p)
        with nt.training() as other:
            other.parameter("weight", 8, 4)
            with self.assertRaises(ValueError):
                other.values(p)


if __name__ == "__main__":
    if sys.argv[1:2] == ["resume"]:
        resume(*sys.argv[2:])
    else:
        unittest.main()
