"""Keeps installerGlobal.json, which says where each converter is, true to what is on the disk.

modelrt, and so vektor, finds the converters by that file: `path` is a converter's folder, `virtual_env` its Python environment
and `install_script` what makes it. Paths are relative to the file's own folder, so that the committed file is right on every
machine; a converter outside that folder is written with its absolute path.

    updateGlobalPaths.py --sync        every converter, from the folders, environments and installer.txt files that are there.
                                       setupEnvs.sh runs it after an install, vektor's sharedLibrariesImport.sh after an update
    updateGlobalPaths.py --parentKey pt2Topte --childKey path --parameter /elsewhere/pt2Topte        one value

The file is replaced in one step, and only when something in it changed: vektor may be reading it.
"""
from __future__ import annotations  # macOS's own python3 is 3.9

import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "installerGlobal.json"

# Each converter and the environment its install script makes
CONVERTERS = {"AOTI4onnx": ".venv", "pt2Topte": ".venv", "pt2ToMlmodel": "venv", "llm2pte": ".venv", "llm2mlx": ".venv"}


def written(path: Path, root: Path) -> str:
    # Not resolved: an environment's folder may be a link, and it is the link that is meant
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def install_script(folder: Path) -> str | None:
    """The first script folder/installer.txt names, as setupEnvs.sh reads it (script<NAME.sh>, the .sh optional)"""
    names = folder / "installer.txt"
    found = re.search(r"^\s*script\s*<([^<>/]+)>\s*$", names.read_text(encoding="utf-8"), re.M) if names.is_file() else None
    if not found:
        return None
    name = found[1]
    return name if (folder / name).exists() or not (folder / f"{name}.sh").exists() else f"{name}.sh"


def synced(data: dict, root: Path) -> dict:
    data = {name: dict(entry) for name, entry in data.items()}
    for name, default_env in CONVERTERS.items():
        entry = data.setdefault(name, {})
        # Where the file says, if it is there; else the folder of its name
        folder = next((f for f in (root / (entry.get("path") or name), root / name) if f.is_dir()), None)
        if folder is None:
            continue
        named = [root / entry["virtual_env"]] if entry.get("virtual_env") else []
        envs = [*named, folder / default_env, folder / ".venv", folder / "venv"]
        env = next((e for e in envs if (e / "bin" / "python").exists()), folder / default_env)
        script = install_script(folder)
        entry["path"] = written(folder, root)
        entry["virtual_env"] = written(env, root)
        entry["install_script"] = written(folder / script, root) if script else None
    return data


def save(data: dict, file: Path) -> bool:
    text = json.dumps(data, indent=4) + "\n"
    if file.is_file() and file.read_text(encoding="utf-8") == text:
        return False
    new = file.with_name(file.name + ".new")
    new.write_text(text, encoding="utf-8")
    os.replace(new, file)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Updates installerGlobal.json.")
    parser.add_argument("--sync", action="store_true", help="every converter, from what is on the disk")
    parser.add_argument("--parameter")
    parser.add_argument("--childKey")
    parser.add_argument("--parentKey")
    args = parser.parse_args()
    one = (args.parameter, args.childKey, args.parentKey)
    if args.sync == any(v is not None for v in one) or (not args.sync and None in one):
        parser.error("either --sync, or --parentKey, --childKey and --parameter")

    data = json.loads(FILE.read_text(encoding="utf-8")) if FILE.is_file() else {}
    if args.sync:
        data = synced(data, ROOT)
    else:
        data.setdefault(args.parentKey, {})[args.childKey] = args.parameter
    if save(data, FILE):
        print(f"updated {FILE}")


if __name__ == "__main__":
    main()
