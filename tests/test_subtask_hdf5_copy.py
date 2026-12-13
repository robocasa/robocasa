import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


MODULE = "robocasa.scripts.dataset_scripts.add_subtask_labels_to_lerobot"
STATES = np.array([[0.0, 1.0], [1.0, 2.0]])


class TestHdf5SubtaskCopy(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "lerobot"
        self.source = self.root / "demo.hdf5"
        self.parquet = self.dataset / "data" / "episode_000000.parquet"

        episode = self.dataset / "extras" / "episode_000000"
        episode.mkdir(parents=True)
        np.savez(episode / "states.npz", states=STATES)
        (episode / "ep_meta.json").write_text("{}")
        with gzip.open(episode / "model.xml.gz", "wt") as model:
            model.write("<mujoco/>")
        (episode.parent / "dataset_meta.json").write_text(
            json.dumps({"env_args": {"env_name": "AddIceCubes"}})
        )

        self.parquet.parent.mkdir()
        pq.write_table(pa.table({"timestamp": [0.0, 0.05]}), self.parquet)
        meta = self.dataset / "meta"
        meta.mkdir()
        (meta / "tasks.jsonl").write_text("")
        (meta / "info.json").write_text('{"features": {}}')
        (meta / "modality.json").write_text("{}")

    def write_source(self, demos):
        with h5py.File(self.source, "w") as hdf5:
            for demo_name, states, label in demos:
                demo = hdf5.create_group(f"data/{demo_name}")
                demo["states"] = states
                for key in ("subtask_lang", "subtask_name", "subtask_stage"):
                    demo[key] = [label.encode()] * len(states)
                demo["subtask_idx"] = np.zeros(len(states), dtype=np.int64)

    def run_cli(self):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                MODULE,
                "--lerobot",
                str(self.dataset),
                "--from-hdf5",
                str(self.source),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_matching_duplicate_states_fail_before_writing(self):
        self.write_source(
            [("demo_2", STATES, "first label"), ("demo_8", STATES, "second label")]
        )
        original = self.parquet.read_bytes()

        proc = self.run_cli()

        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("episode 0: multiple hdf5 demos", proc.stderr)
        self.assertIn("WITHOUT --from-hdf5", proc.stderr)
        self.assertEqual(self.parquet.read_bytes(), original)
        self.assertFalse((self.dataset / "_subtask_backup").exists())

    def test_unrelated_duplicates_do_not_block_unique_match(self):
        self.write_source(
            [
                ("demo_2", STATES + 8, "unrelated first"),
                ("demo_8", STATES + 8, "unrelated second"),
                ("demo_9", STATES, "matching label"),
            ]
        )

        proc = self.run_cli()

        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        annotation = pq.read_table(self.parquet)["annotation.human.subtask"]
        tasks = {
            item["task_index"]: item["task"]
            for item in map(
                json.loads,
                (self.dataset / "meta" / "tasks.jsonl").read_text().splitlines(),
            )
        }
        self.assertEqual(
            [tasks[index] for index in annotation.to_pylist()], ["matching label"] * 2
        )
