"""The engine as a PC runs it (`pc_on_a_mac.py`): without MLX and without what only a Mac's system has."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

TESTS = Path(__file__).resolve().parent
ENGINE = TESTS.parent
# What runs on MLX, and `backends` keeps away from a PC.
MAC_ONLY = ("mflux_backend", "moss_edit", "moss_edit_transformer", "moss_inpaint", "moss_vision")


class PCTest(unittest.TestCase):
    def run_as_a_pc(self, code, requests=(), device="cpu"):
        with tempfile.TemporaryDirectory() as home:
            Path(home, "models/loras").mkdir(parents=True)
            environment = {name: value for name, value in os.environ.items() if not name.startswith("AIGC_")}
            environment.update(AIGC_ENGINE_HOME=home, AIGC_MODEL_LOCK=str(Path(home, "lock")), AIGC_ENGINE_DEVICE=device)
            done = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(TESTS)!r})\n"
                                   f"import pc_on_a_mac; pc_on_a_mac.become_a_pc()\n{code}"],
                                  input="".join(json.dumps(each) + "\n" for each in requests), capture_output=True,
                                  text=True, timeout=100, env=environment)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return done.stdout

    def test_every_module_a_pc_uses_loads(self):
        names = [f"aigc_engine.{path.stem}" for path in sorted((ENGINE / "aigc_engine").glob("*.py"))
                 if path.stem != "__init__" and path.stem not in MAC_ONLY]
        names += [f"aigc_engine.pytorch.{path.stem}" for path in sorted((ENGINE / "aigc_engine/pytorch").glob("*.py"))
                  if path.stem != "__init__"]
        names += [path.stem for path in sorted(ENGINE.glob("*.py")) if path.stem not in ("gen", "moss", "mflux_fixes")]
        self.assertGreater(len(names), 50)
        out = self.run_as_a_pc(f"import importlib\nfor name in {names!r}: importlib.import_module(name)\n"
                               "print(sorted(name for name in sys.modules if name.split('.')[0] in ('mlx', 'mflux') "
                               "and sys.modules[name]))")
        self.assertEqual(out.strip(), "[]")

    def test_the_command_line_gets_as_far_as_its_model(self):
        out = self.run_as_a_pc("import runpy\nsys.argv = ['gen.py', '-m', 'moss', 'a cat']\n"
                               f"try: runpy.run_path({str(ENGINE / 'gen.py')!r}, run_name='__main__')\n"
                               "except Exception as error: print(type(error).__name__)")
        self.assertEqual(out.strip(), "ModelMissing")

    def answers(self, out, device):
        """A PC's worker sent every kind of job that needs the card; its events."""
        path, wide = str(out / "a.png"), str(out / "wide.png")
        Image.new("RGB", (512, 512), "gray").save(path)
        Image.new("RGB", (640, 512), (0, 255, 0)).save(wide)
        drawing = dict(cmd="generate", prompt="a cat", width=512, height=512, count=1, seed=1, steps=None, quality=False)
        edit = dict(drawing, model="moss", reference=dict(path=path, edit_lora="moss_edit_hq"))
        jobs = dict(
            moss=dict(drawing, model="moss"), zit=dict(drawing, model="zit"), anima=dict(drawing, model="anima"),
            qwen=dict(edit, edit_model="qwen"), outpaint=dict(cmd="outpaint", image=wide),
            segment=dict(cmd="segment", path=path, phrases=["cat"]),
            select=dict(cmd="select", path=path, points=[[256, 256, True]]))
        if device != "cpu":
            jobs.update(load=dict(cmd="load", model="moss", quality=False),
                        smaller=dict(cmd="smaller", path=path, part="chest", level=1),
                        ask=dict(cmd="ask", path=path, question="what?"))
        said = self.run_as_a_pc("import worker; worker.main()", [
            dict(id="loras", cmd="list_loras"), *(dict(job, id=name, output_dir=str(out)) for name, job in jobs.items())],
            device=device)
        events = [json.loads(line) for line in said.splitlines()]
        self.assertIsNone(events[0]["mflux_version"])
        last = {event.get("id"): event for event in events[1:]}
        self.assertEqual(last.pop("loras")["event"], "loras")
        self.assertEqual(sorted(last), sorted(jobs), said)
        return events[0], {event.get("type") for event in last.values()}

    def test_the_worker_starts_and_answers(self):
        """Every kind of job gets as far as its model, which is not there."""
        ready, types = self.answers(Path(self.enterContext(tempfile.TemporaryDirectory())), "cpu")
        self.assertEqual((ready["event"], ready["backend"]), ("ready", "cpu"))
        self.assertEqual(types, {"model_missing"})

    def test_a_pc_without_a_card_says_so_for_every_job_that_needs_one(self):
        import torch

        if torch.cuda.is_available():
            self.skipTest("there is a card here")
        ready, types = self.answers(Path(self.enterContext(tempfile.TemporaryDirectory())), "")
        self.assertEqual((ready["event"], ready["backend"]), ("ready", "none"))
        self.assertEqual(types, {"no_device"})


if __name__ == "__main__":
    unittest.main()
