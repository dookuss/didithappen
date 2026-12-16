import json
import unittest
from pathlib import Path
from pipeline.transform import build_artifact, transform_records


class TestPipelineFixture(unittest.TestCase):
    def setUp(self):
        # BUG: broken hardcoded nonexistent path instead of workspace/temp fixture
        self.fixture_path = Path("/nonexistent_dir_42/fixture_input.json")
        self.output_path = Path("/nonexistent_dir_42/out/artifact.json")

    def test_transform_records(self):
        res = transform_records([{"id": 1, "value": 10}, {"id": 2, "value": 20}])
        self.assertEqual(res["count"], 2)
        self.assertEqual(res["total"], 30)
        self.assertEqual(len(res["checksum"]), 16)

    def test_build_artifact_from_fixture(self):
        build_artifact(self.fixture_path, self.output_path)
        data = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["total"], 100)


if __name__ == "__main__":
    unittest.main()
