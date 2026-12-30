"""Check the frozen build and score inputs and reconstruct the drive from checkpoint exports."""

import hashlib
import json
from pathlib import Path
from .pilot import settings
from .package import compose
from .reproduce import ROOT


def fingerprint():
    folder = ROOT.parent
    files = [
        *folder.glob("*.py"),
        *Path("workbench").rglob("*.py"),
        folder / "step.c",
        folder / "extra-v1.json",
        *ROOT.rglob("*"),
        folder / "selection.txt",
        folder / "recipe.json",
        folder / "controllers" / "best.json",
    ]
    return {
        str(file.resolve().relative_to(Path.cwd())): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(files)
        if file.is_file() and "__pycache__" not in file.parts
    }


def verify():
    folder = ROOT.parent
    name = (folder / "selection.txt").read_text().strip()
    recipe = json.loads((folder / "recipe.json").read_text())
    if compose(**recipe) != settings(name) or settings(name) != settings("best"):
        raise ValueError("Controller differs from the selection or recipe")
    return name


if __name__ == "__main__":
    print(verify())
    path = ROOT.parent / "selection.sha256.json"
    files = fingerprint()
    if path.exists():
        recorded = json.loads(path.read_text())
        changed = [k for k, v in recorded.items() if files.get(k) != v]
        if changed:
            raise ValueError(changed)
        print(f"Verified {len(recorded)} files")
    else:
        path.write_text(json.dumps(files, indent=2) + "\n")
        print(f"Recorded {len(files)} files")
