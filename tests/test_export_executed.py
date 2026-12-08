"""The export step must not publish paths from the developer's machine."""

from __future__ import annotations

import importlib.util
from pathlib import Path, PureWindowsPath

import nbformat

_SPEC = importlib.util.spec_from_file_location(
    "export_executed", Path(__file__).resolve().parents[1] / "scripts" / "export_executed.py"
)
export_executed = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export_executed)


def _notebook(stderr: str) -> nbformat.NotebookNode:
    cell = nbformat.v4.new_code_cell("import tqdm")
    cell.outputs = [nbformat.v4.new_output("stream", name="stderr", text=stderr)]
    nb = nbformat.v4.new_notebook(cells=[cell])
    nb.metadata["papermill"] = {"input_path": "somewhere"}
    return nb


def test_windows_venv_path_in_a_warning_becomes_relative():
    root = PureWindowsPath(r"C:\Users\someone\Documents\project")
    warning = rf"{root}\.venv\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found."
    nb = export_executed.scrub(_notebook(warning), root=root)
    text = nbformat.writes(nb)
    assert export_executed.HOME_PATH.search(text) is None
    assert r".venv\\Lib\\site-packages\\tqdm" in text
    assert "papermill" not in nb.metadata


def test_paths_outside_the_project_are_still_caught():
    warning = r"C:\Users\someone\elsewhere\thing.py:1: UserWarning: x"
    nb = export_executed.scrub(
        _notebook(warning), root=PureWindowsPath(r"C:\Users\someone\project")
    )
    assert export_executed.HOME_PATH.search(nbformat.writes(nb)) is not None
