"""installerGlobal.json, by which modelrt and vektor find the converters, and updateGlobalPaths.py, which keeps it true."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import updateGlobalPaths as paths  # noqa: E402


def checkout(root: Path) -> Path:
    for name in paths.CONVERTERS:
        (root / name).mkdir(parents=True)
        (root / name / "installer.txt").write_text(f"script<get_{name}>\n")
        (root / name / f"get_{name}.sh").touch()
    return root


def env(folder: Path) -> Path:
    (folder / "bin").mkdir(parents=True)
    (folder / "bin" / "python").touch()
    return folder


def test_the_committed_file_is_in_sync():
    data = json.loads(paths.FILE.read_text())
    assert paths.synced(data, ROOT) == data
    assert set(data) == set(paths.CONVERTERS)


def test_everything_is_relative_and_a_second_sync_changes_nothing(tmp_path):
    data = paths.synced({"AOTI4onnx": {"path": "gone", "virtual_env": None, "url": "u"}}, checkout(tmp_path))
    assert data["AOTI4onnx"] == {"path": "AOTI4onnx", "virtual_env": "AOTI4onnx/.venv", "url": "u",
                                 "install_script": "AOTI4onnx/get_AOTI4onnx.sh"}
    assert data["pt2ToMlmodel"]["virtual_env"] == "pt2ToMlmodel/venv"
    assert paths.synced(data, tmp_path) == data


def test_the_environment_that_is_there(tmp_path):
    env(checkout(tmp_path) / "pt2Topte" / "venv")
    assert paths.synced({}, tmp_path)["pt2Topte"]["virtual_env"] == "pt2Topte/venv"


def test_a_converter_kept_elsewhere(tmp_path):
    root, elsewhere = checkout(tmp_path / "root"), tmp_path / "elsewhere"
    env(elsewhere / ".venv")
    entry = paths.synced({"pt2Topte": {"path": str(elsewhere)}}, root)["pt2Topte"]
    assert entry == {"path": str(elsewhere), "virtual_env": str(elsewhere / ".venv"), "install_script": None}


def test_written_only_when_it_changed(tmp_path):
    file = tmp_path / "installerGlobal.json"
    assert paths.save({"a": {}}, file) and not paths.save({"a": {}}, file)
    assert [f.name for f in tmp_path.iterdir()] == [file.name]
