# Image engine

An engine that generates and edits pictures on your own computer. It is a separate process: applications drive it over JSON Lines, and it can also be used directly from the command line.

- Generating: Z-Image-Turbo, Anima, MOSS.
- Editing: by words, markers, a selection or a reference picture (MOSS, Qwen-Image).
- Outpainting (FLUX.2 klein), selecting parts by words or clicks (SAM 3), upscaling.

## Supported systems

- **Mac with Apple silicon** (MLX), needs Python 3.12. Developed and used on a machine with 24 GB of memory.
- **Windows x64 with an NVIDIA graphics card** (PyTorch), needs 64-bit Python 3.12. **Only partly tested**: on Windows Server 2025 with an NVIDIA L4 (24 GB, and limited to 6 GB), generating with MOSS, Qwen and SAM 3, LoRAs, editing, redrawing and selections were tried; outpainting, Z-Image and Anima have not been tried on a real card. What was added after that test has not been run on Windows: the installation that applications call (`--json`), and the handling of too little video memory and of graphics card errors. The install script also recognises AMD cards, but it has not been tried on any AMD card. Details are in the "On a PC" section of the [protocol document](design/engine-protocol.md).

## Installation

Mac:

```bash
tools/install.sh
engine/.venv/bin/python engine/model_presence.py status
engine/.venv/bin/python engine/model_presence.py download PART...
```

Windows:

```bat
tools\install.cmd
engine\.venv\Scripts\python.exe engine\model_presence.py status
engine\.venv\Scripts\python.exe engine\model_presence.py download PART...
```

`status` lists the model parts and whether each is downloaded; download what you need. Models go in `engine/models/`, or in `$AIGC_ENGINE_HOME/models/` when `AIGC_ENGINE_HOME` (an absolute path) is set.

## Usage

Command line (shown for the Mac):

```bash
tools/when-quiet.sh engine/.venv/bin/python engine/gen.py -m moss "a cat by the window"
```

`tools/when-quiet.sh` queues commands that load a model, so that only one model is loaded at a time.

From a program: start `engine/.venv/bin/python engine/worker.py`, read the `ready` line, check `protocol_version` and `capabilities`, then send commands. Requests, events, directories, environment variables and the installation interface are all described in [design/engine-protocol.md](design/engine-protocol.md).

`tools/pack.py --out DIR` packs the files of the current commit that installing and running need into a zip, for applications to download.

## Tests

```bash
cd engine && .venv/bin/python -m unittest discover -s tests
```

No real model is loaded. To test with real models (the results can be compared with another computer's):

```bash
tools/when-quiet.sh engine/.venv/bin/python tools/selftest.py --out DIR [--compare OTHER_DIR]
```

## License

Copyright (C) 2026 z0000l

The code in this repository is released under [GPLv3](LICENSE). Code taken or ported from other projects, and their notices, are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). Model weights are not in the repository; each has its own license and authors, all listed in the same file. Among them, Qwen-Image and Anima are **not for commercial use**.
