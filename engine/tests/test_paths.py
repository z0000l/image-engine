import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from aigc_engine import paths  # noqa: E402

# Every module that names a folder under models/, printed with the paths it ended up with.
PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from aigc_engine import paths, models, loras, moss_reference, qwen_edit, segment, lama
import worker
out = dict(
    home=paths.HOME, models=paths.MODELS, loras=paths.LORAS, staging=paths.STAGING, state=paths.STATE,
    hf_home=paths.HF_HOME, download_lock=paths.DOWNLOAD_LOCK, model_lock=paths.MODEL_LOCK,
    moss=models.MOSS_MODEL, turbo4=models.MOSS_LORAS["turbo4"][0], dmd8=models.MOSS_LORAS["dmd8"][0],
    zit=models.model_variant("zit", False).path, anima=models.model_variant("anima", False).path,
    anima_q=models.model_variant("anima", True).path, qwen=models.qwen_edit_variant().path,
    lora_dir=loras.LORA_DIR, vision=moss_reference.VISION_WEIGHTS, qwen_edit=qwen_edit.MODEL,
    sam3=segment.MODEL_DIR, lama=lama.MODEL, worker_sam3=worker.SEGMENT_MODEL, worker_fill=worker.FILL_MODEL)
print(json.dumps({k: str(v) for k, v in out.items()}))
"""


def probe(**env):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("AIGC_")}
    environment.update(env)
    done = subprocess.run([sys.executable, "-c", PROBE, str(ENGINE)], env=environment, capture_output=True, text=True,
                          timeout=100)
    if done.returncode:
        raise AssertionError(done.stderr)
    return {k: Path(v) for k, v in json.loads(done.stdout.splitlines()[-1]).items()}


def locations(home):
    models = home / "models"
    return dict(
        home=home, models=models, loras=models / "loras", staging=models / ".download", state=home / ".state",
        hf_home=home / ".state/hf-home", download_lock=models / ".download.lock",
        moss=models / "q8", turbo4=models / "turbo4/lora.safetensors", dmd8=models / "dmd8/lora_latest.safetensors",
        zit=models / "zit-q8", anima=models / "anima-turbo-q8", anima_q=models / "anima-aesthetic-q8",
        qwen=models / "qwen21-edit", lora_dir=models / "loras", vision=models / "q8-vision/model.safetensors",
        qwen_edit=models / "qwen21-edit", sam3=models / "sam3", lama=models / "lama/big-lama.safetensors",
        worker_sam3=models / "sam3", worker_fill=models / "lama/big-lama.safetensors")


class PathsTest(unittest.TestCase):
    def test_default_layout_is_the_engine_folder(self):
        found = probe()
        expected = dict(locations(ENGINE), model_lock=Path("/tmp/aigc-model.lock"))
        self.assertEqual(found, expected)

    def test_home_variable_moves_models_and_state_but_not_the_machine_wide_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory).resolve()
            found = probe(AIGC_ENGINE_HOME=str(home))
            self.assertEqual(found, dict(locations(home), model_lock=Path("/tmp/aigc-model.lock")))

    def test_lock_variable_moves_the_model_lock(self):
        self.assertEqual(probe(AIGC_MODEL_LOCK="/tmp/other.lock")["model_lock"], Path("/tmp/other.lock"))

    def test_an_empty_variable_is_the_default_and_a_relative_one_is_refused(self):
        self.assertEqual(paths.engine_home({"AIGC_ENGINE_HOME": ""}), paths.ENGINE_ROOT)
        self.assertEqual(paths.engine_home({}), paths.ENGINE_ROOT)
        with self.assertRaises(ValueError):
            paths.engine_home({"AIGC_ENGINE_HOME": "models-here"})

    def test_functions_take_another_home(self):
        home = Path("/somewhere/else")
        self.assertEqual(paths.staging_dir(home), home / "models/.download")
        self.assertEqual(paths.hf_home(home), home / ".state/hf-home")
        self.assertEqual(paths.download_lock(home), home / "models/.download.lock")
        self.assertEqual(paths.loras_dir(home), home / "models/loras")

    def test_engine_python_is_the_code_venv_unless_overridden(self):
        self.assertEqual(paths.engine_python({}), ENGINE / ".venv/bin/python")
        self.assertEqual(paths.engine_python({"AIGC_ENGINE_PYTHON": "/x/python"}), Path("/x/python"))


class PresenceHomeTest(unittest.TestCase):
    def test_status_looks_in_the_home_and_reads_the_lock_from_the_code(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory).resolve()
            stray = home / "models/turbo4/lora.safetensors"
            stray.parent.mkdir(parents=True)
            stray.write_bytes(b"x" * 7)
            environment = dict(os.environ, AIGC_ENGINE_HOME=str(home))
            done = subprocess.run([sys.executable, "-I", str(ENGINE / "model_presence.py"), "status"], env=environment,
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            parts = {part["id"]: part for model in json.loads(done.stdout)["models"] for part in model["parts"]}
            self.assertEqual(parts["moss/turbo4"]["bytes"], 7)
            self.assertFalse(parts["moss/turbo4"]["present"])
            # Sizes come from versions.lock.json in the engine folder, which the home does not have.
            self.assertGreater(parts["moss/turbo4"]["download_bytes"], 0)
            self.assertGreater(parts["moss/main"]["download_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
