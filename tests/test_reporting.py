"""CPU checks for benchmark result handling."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Reporting(unittest.TestCase):
    def plot(self, warm, timed):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "bench.csv"
            data.write_text(
                "gpu,stage,M,ms,gflops,pct_of_cublas,rel_fro_err,timed_rel_fro_err,timed_max_abs_err\n"
                f"test,stage,1024,1,100,75,{warm},{timed},0.1\n"
            )
            return subprocess.run(
                [sys.executable, "-S", ROOT / "scripts/plot.py", data],
                capture_output=True, text=True, check=False,
            )

    def test_invalid_measurements_are_never_plotted(self):
        for warm, timed in [("0", "1"), ("0", "nan"), ("1e-4", "0"), ("0", ""), ("0", "-1")]:
            with self.subTest(warm=warm, timed=timed):
                result = self.plot(warm, timed)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("GFLOP/s", result.stdout)

    def test_valid_measurement(self):
        self.assertEqual(self.plot("1e-6", "2e-6").returncode, 0)

    def test_colab_propagates_failure(self):
        for build, bench, expected in [(2, 0, 2), (0, 3, 3)]:
            cmd = f"""
            function cmake {{ return {build}; }}
            function ./build/gemm_bench {{ return {bench}; }}
            source scripts/colab_run.sh
            """
            run = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(run.returncode, expected)
            self.assertNotIn(b"===CSV===", run.stdout)
