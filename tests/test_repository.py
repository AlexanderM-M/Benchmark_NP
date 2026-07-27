from __future__ import annotations

import json
import importlib
from pathlib import Path
import py_compile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PYTHON_FILES = [
    ROOT / "run_analysis.py",
    *sorted((ROOT / "Figures").glob("*.py")),
]


class RepositoryChecks(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        for name in [
            "run_analysis.py",
            "Benchmark_analysis_clean.ipynb",
            "DATA_DICTIONARY.md",
            "environment.yml",
            "LICENSE",
            "requirements.txt",
            "CITATION.cff",
        ]:
            self.assertTrue((ROOT / name).is_file(), name)

    def test_python_files_compile(self) -> None:
        for path in PYTHON_FILES:
            py_compile.compile(path, doraise=True)

    def test_analysis_dependencies_import(self) -> None:
        for package in [
            "IPython",
            "matplotlib",
            "numpy",
            "openpyxl",
            "pandas",
            "scipy",
            "statsmodels",
        ]:
            importlib.import_module(package)

    def test_only_canonical_input_name_is_used(self) -> None:
        forbidden = "Sequencing" + "_data.xlsx"
        for path in ROOT.rglob("*"):
            if (
                path.is_file()
                and ".git" not in path.parts
                and "__pycache__" not in path.parts
            ):
                try:
                    content = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                self.assertNotIn(forbidden, content, str(path.relative_to(ROOT)))

    def test_notebook_has_no_saved_outputs(self) -> None:
        notebook = json.loads(
            (ROOT / "Benchmark_analysis_clean.ipynb").read_text(encoding="utf-8")
        )
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code":
                self.assertEqual(cell.get("outputs", []), [], f"cell {index}")
                self.assertIsNone(cell.get("execution_count"), f"cell {index}")

    def test_notebook_uses_canonical_input(self) -> None:
        content = (ROOT / "Benchmark_analysis_clean.ipynb").read_text(
            encoding="utf-8"
        )
        self.assertIn("input_excel.xlsx", content)


if __name__ == "__main__":
    unittest.main()
