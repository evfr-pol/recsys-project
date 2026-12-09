import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def without_data_table(md: str) -> str:
    return re.sub(r"## Данные\n.*?(?=\n## )", "", md, flags=re.S).lstrip("\n")


def test_report_tables_reproduce_final_results(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    for f in ("summary.csv", "runs.csv"):
        (res / f).write_bytes((ROOT / "final_results" / f).read_bytes())
    subprocess.run([sys.executable, str(ROOT / "scripts/report_tables.py"), "--res", str(res), "--data", str(tmp_path),
                    "--abl-c", str(ROOT / "final_results/ablation_c")], check=True)
    expected = without_data_table((ROOT / "final_results/tables/tables.md").read_text())
    assert (res / "tables/tables.md").read_text() == expected
