import json
from importlib import resources
from pathlib import Path


def test_packaged_schema_matches_repository_schema():
    packaged = json.loads(resources.files("lumen").joinpath("manifest.schema.json").read_text())
    root = json.loads(Path("schemas/manifest.schema.json").read_text())
    assert packaged == root
