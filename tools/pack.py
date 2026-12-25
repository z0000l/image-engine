"""Packs the engine into image-engine-<version>.zip, what an application downloads to install it.

  python3 tools/pack.py --out DIR

The files are those of HEAD, not of the working tree: engine/ without its tests (the licences of code taken from
others lie in it), the two installers with install_pc.py, selftest.py, the README, the protocol, LICENSE and
THIRD-PARTY-NOTICES.md. `package.json` at the root names the package: its version (ENGINE_VERSION, a hyphen and how
many commits HEAD has, so that a newer engine is told from the one an application has), the protocol's, and every
model part with its size. A commit gives the same bytes on any computer: the files are stored as they are, in the
order of their names, all with one date. Prints one JSON object {path, version, bytes, sha256}. Standard library
only.
"""

import argparse
import ast
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "image-engine"
FILES = ("LICENSE", "THIRD-PARTY-NOTICES.md", "README.md", "design/engine-protocol.md", "tools/install.cmd",
         "tools/install.sh", "tools/install_pc.py", "tools/selftest.py")
TESTS = "engine/tests/"
DATE = (1980, 1, 1, 0, 0, 0)  # the earliest a zip can say
UNIX = 3
# Run with the package's own `engine/` as its argument: what each model part takes and downloads, by its own list.
PARTS = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import model_presence
lock = model_presence.read_lock(Path(sys.argv[1]))
print(json.dumps([dict(id=part.id, bytes=sum(size for _, size in model_presence.expected_files(part, lock)),
                       download_bytes=model_presence.download_bytes(part, lock)) for part in model_presence.PARTS]))
"""


def git(*arguments, given=None):
    return subprocess.run(["git", "-C", str(ROOT), *arguments], input=given, capture_output=True, check=True).stdout


def committed():
    """{path: (mode, content)} of what of HEAD goes into the package."""
    chosen = []
    for entry in git("ls-tree", "-r", "-z", "HEAD").split(b"\0")[:-1]:
        about, path = entry.split(b"\t", 1)
        mode, _, blob = about.decode().split()
        path = path.decode()
        if path in FILES or path.startswith("engine/") and not path.startswith(TESTS):
            if mode not in ("100644", "100755"):
                raise SystemExit(f"{path} is a link or a repository of its own: a package holds files only")
            chosen.append((path, int(mode, 8), blob))
    if absent := set(FILES) - {path for path, _, _ in chosen}:
        raise SystemExit(f"not in HEAD: {', '.join(sorted(absent))}")
    told = io.BytesIO(git("cat-file", "--batch", given="".join(f"{blob}\n" for _, _, blob in chosen).encode()))
    files = {}
    for path, mode, _ in chosen:
        size = int(told.readline().split()[2])
        files[path] = mode, told.read(size)
        told.read(1)  # the newline behind it
    return files


def constant(source, name):
    """The value `name` is given in the Python `source`."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(to, ast.Name) and to.id == name for to in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{name} is not set in engine/worker.py")


def model_parts(files):
    with tempfile.TemporaryDirectory() as folder:
        for path, (_, content) in files.items():
            if path.startswith("engine/"):
                there = Path(folder, path)
                there.parent.mkdir(parents=True, exist_ok=True)
                there.write_bytes(content)
        done = subprocess.run([sys.executable, "-I", "-B", "-c", PARTS, str(Path(folder, "engine"))],
                              capture_output=True, check=False)
    if done.returncode:
        raise SystemExit(done.stderr.decode("utf-8", "replace"))
    return json.loads(done.stdout)


def pack(out):
    """Writes the package into the folder `out`; what is said about it."""
    files = committed()
    worker = files["engine/worker.py"][1]
    version = f"{constant(worker, 'ENGINE_VERSION')}-{int(git('rev-list', '--count', 'HEAD'))}"
    about = dict(name=NAME, version=version, protocol_version=constant(worker, "PROTOCOL_VERSION"),
                 parts=model_parts(files))
    files["package.json"] = 0o100644, (json.dumps(about, indent=1) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{NAME}-{version}.zip"
    partial = path.with_name(path.name + ".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as packed:
        for name, (mode, content) in sorted(files.items()):
            entry = zipfile.ZipInfo(name, DATE)
            entry.create_system, entry.external_attr = UNIX, mode << 16
            packed.writestr(entry, content)
    partial.replace(path)
    content = path.read_bytes()
    return dict(path=str(path), version=version, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the folder the package is written into")
    print(json.dumps(pack(parser.parse_args(argv).out.resolve())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
