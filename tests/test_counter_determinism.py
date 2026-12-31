"""Regression test verifying RoboCasa counter region deduplication is deterministic (Issue #236)."""

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

COUNTER_PY = (
    Path(__file__).resolve().parent.parent
    / "robocasa"
    / "models"
    / "fixtures"
    / "counter.py"
)


class TestCounterRegionDeterminism(unittest.TestCase):
    def test_get_reset_regions_does_not_use_list_set(self):
        """Ensure Counter.get_reset_regions never deduplicates XML elements via list(set(...))."""
        source = COUNTER_PY.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(COUNTER_PY))

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_reset_regions":
                func_src = ast.get_source_segment(source, node) or ""
                self.assertNotIn(
                    "list(set(valid_geoms))",
                    func_src,
                    "Counter.get_reset_regions must preserve deterministic order; "
                    "use list(dict.fromkeys(valid_geoms)) instead of list(set(valid_geoms)).",
                )
                self.assertIn("dict.fromkeys(valid_geoms)", func_src)
                return
        self.fail("Could not find Counter.get_reset_regions in counter.py")

    def test_dict_fromkeys_order_invariant_across_hashseeds(self):
        """Deduplicating xml.etree.ElementTree.Element with dict.fromkeys stays identical across PYTHONHASHSEED."""
        snippet = (
            "import xml.etree.ElementTree as ET\n"
            "e = [ET.Element('geom', name=n) for n in ('top_left', 'top_right', 'top_front')]\n"
            "valid = [e[0], e[1], e[0], e[2], e[1]]\n"
            "print(','.join(x.attrib['name'] for x in dict.fromkeys(valid)))\n"
        )
        outputs = set()
        for seed in ("1", "7", "42", "999"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            out = subprocess.check_output(
                [sys.executable, "-c", snippet], env=env, text=True
            ).strip()
            outputs.add(out)
        self.assertEqual(outputs, {"top_left,top_right,top_front"})

    def test_asset_discovery_listdir_is_sorted(self):
        """Ensure os.listdir() loops used to build object/fixture lists are sorted."""
        repo_root = COUNTER_PY.resolve().parent.parent.parent.parent
        checks = [
            (
                repo_root / "robocasa" / "environments" / "kitchen" / "kitchen.py",
                "for subdir in os.listdir(base_dir):",
            ),
            (
                repo_root / "robocasa" / "models" / "objects" / "kitchen_object_utils.py",
                "for model_name in os.listdir(cat_path):",
            ),
            (
                repo_root / "robocasa" / "models" / "objects" / "kitchen_object_utils.py",
                "for sub_name in os.listdir(model_dir):",
            ),
            (
                repo_root / "robocasa" / "utils" / "groot_utils" / "groot_dataset.py",
                "parquet_files = list((self.dataset_path).glob(LE_ROBOT_DATA_FILENAME))",
            ),
        ]
        for path, forbidden in checks:
            src = path.read_text(encoding="utf-8")
            self.assertNotIn(forbidden, src, f"Unsorted os.listdir in {path}: {forbidden}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
