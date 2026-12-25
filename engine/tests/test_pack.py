"""The package `tools/pack.py` makes of HEAD."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))

import model_presence  # noqa: E402
import worker  # noqa: E402

TOOLS = {"tools/install.cmd", "tools/install.sh", "tools/install_pc.py", "tools/selftest.py"}


def pack(out):
    done = subprocess.run([sys.executable, str(ROOT / "tools/pack.py"), "--out", str(out)], capture_output=True,
                          text=True, timeout=60, check=True)
    return json.loads(done.stdout)


class PackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.said = pack(Path(cls.folder.name, "one"))
        with zipfile.ZipFile(cls.said["path"]) as packed:
            cls.entries = {info.filename: info for info in packed.infolist()}
            cls.about = json.loads(packed.read("package.json"))
            cls.broken = packed.testzip()

    def test_what_is_said_about_it(self):
        content = Path(self.said["path"]).read_bytes()
        self.assertEqual(Path(self.said["path"]).name, f"image-engine-{self.said['version']}.zip")
        self.assertEqual((self.said["bytes"], self.said["sha256"]), (len(content), hashlib.sha256(content).hexdigest()))
        self.assertIsNone(self.broken)

    def test_the_same_commit_gives_the_same_bytes(self):
        again = pack(Path(self.folder.name, "two"))
        self.assertEqual(again["sha256"], self.said["sha256"])

    def test_what_is_in_it(self):
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.splitlines()
        modes = {line.split("\t")[1]: int(line.split()[0], 8) for line in listed}
        wanted = {path for path in modes if path.startswith("engine/") and not path.startswith("engine/tests/")}
        wanted |= TOOLS | {"README.md", "design/engine-protocol.md", "LICENSE", "THIRD-PARTY-NOTICES.md"}
        self.assertEqual(set(self.entries), wanted | {"package.json"})
        for name in ("engine/worker.py", "engine/model_presence.py", "engine/versions.lock.json",
                     "engine/requirements-pc.lock", "engine/aigc_engine/sam3/LICENSE", "LICENSE",
                     "THIRD-PARTY-NOTICES.md"):
            self.assertIn(name, self.entries)
        # Who unpacks it sets the execute bit where the zip says so.
        self.assertEqual({name: info.external_attr >> 16 for name, info in self.entries.items() if name in modes},
                         {name: modes[name] for name in self.entries if name in modes})

    def test_the_version_counts_the_commits(self):
        count = subprocess.run(["git", "-C", str(ROOT), "rev-list", "--count", "HEAD"], capture_output=True, text=True,
                               check=True).stdout.strip()
        version = f"{worker.ENGINE_VERSION}-{count}"
        self.assertEqual((self.said["version"], self.about["version"], Path(self.said["path"]).name),
                         (version, version, f"image-engine-{version}.zip"))

    def test_package_json(self):
        self.assertEqual(self.about["name"], "image-engine")
        self.assertEqual((self.about["version"], self.about["protocol_version"]), (self.said["version"], 1))
        parts = {part["id"]: part for part in self.about["parts"]}
        self.assertEqual(list(parts), [part.id for part in model_presence.PARTS])
        lock = model_presence.read_lock(ROOT / "engine")
        for part in model_presence.PARTS:
            self.assertGreater(parts[part.id]["bytes"], 0, part.id)
            self.assertEqual(parts[part.id]["download_bytes"], model_presence.download_bytes(part, lock), part.id)


if __name__ == "__main__":
    unittest.main()
