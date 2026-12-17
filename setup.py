"""Build hook: bundle the pack config and model checkpoints into the wheel.

The files stay where they are in git (``configs/`` and ``artifacts/models/``).
At wheel-build time they are copied into ``uav_battery_ivhm/_data/`` so that a
regular (non-editable) ``pip install .`` works outside the source checkout.
Editable installs skip the copy and keep reading from the repository itself.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent

# Paths are relative to the repo root and are preserved under _data/.
BUNDLED_FILES = (
    "configs/battery_pack.yaml",
    "artifacts/models/ecm_params.json",
    "artifacts/models/soh_hybrid_nn.pt",
    "artifacts/models/particle_filter_rul.json",
)


class BuildPyWithData(build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        missing = [rel for rel in BUNDLED_FILES if not (ROOT / rel).is_file()]
        if missing:
            raise FileNotFoundError(
                "Cannot bundle package data; missing from the source tree: " + ", ".join(missing)
            )
        dest_root = Path(self.build_lib) / "uav_battery_ivhm" / "_data"
        for rel in BUNDLED_FILES:
            dest = dest_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dest)
            self.announce(f"bundled {rel} -> {dest}", level=2)


setup(cmdclass={"build_py": BuildPyWithData})
