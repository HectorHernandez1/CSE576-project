"""Exercise the export entry point with tiny data fixtures and the real guard validator."""

import argparse
import json
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from mmrqr.rewrite.anchor_guard import query_sha256

ROOT = Path(__file__).resolve().parents[1]


class AnchorExportTests(unittest.TestCase):
    def test_export_converts_loaded_anchor_tuples_to_snapshot_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            anchors, rewrites = root / "anchors", root / "rewrites"
            anchors.mkdir()
            rewrites.mkdir()
            original = "FEMA flood zone 120"
            values = {"rare_terms": ["flood"], "entities": ["FEMA"], "numerics": ["120"]}
            (anchors / "fixture.jsonl").write_text(json.dumps({
                "query_id": "0", "source_sha256": query_sha256(original), "anchors": values}) + "\n")
            (rewrites / "fixture.jsonl").write_text(json.dumps({
                "query_id": "0", "text": original, "model": "fixture", "n_tokens": 5,
                "finish_reason": "stop"}) + "\n")
            config = {"anchor_guard": {"max_edit_ratio": .5, "max_new_tokens": 100},
                      "captioning": {"model": "fixture"}, "text_assembly": {"image_template": "fixture"}}

            def parser(doc):
                result = argparse.ArgumentParser(description=doc)
                result.add_argument("--subset", nargs="+")
                result.add_argument("--limit", type=int)
                return result

            # Replace data/config adapters only; anchor loading, hash checks, validation,
            # serialization and the actual exporter entry point execute unchanged.
            adapters = {
                "mmrqr.common.cli": dict(common_parser=parser,
                    resolve=lambda args: (config, args.subset, root, root)),
                "mmrqr.common.config": dict(REPO_ROOT=root,
                    ArtifactLayout=lambda *args: types.SimpleNamespace(captions_file=root / "captions.jsonl")),
                "mmrqr.common.mrmr_data": dict(load_subset=lambda *args: ([], [{"id": "0", "text": original}], {})),
                "mmrqr.common.text_assembly": dict(query_text=lambda query, *args: query["text"]),
                "mmrqr.index.captioning": dict(CaptionCache=lambda path: types.SimpleNamespace(captions={})),
            }
            modules = {}
            for name, members in adapters.items():
                module = types.ModuleType(name)
                module.__dict__.update(members)
                modules[name] = module
            out = root / "snapshot.json"
            argv = ["export_anchor_analysis.py", "--subset", "fixture", "--anchors", str(anchors),
                    "--candidate", "candidate", str(rewrites), "--out", str(out)]
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
                runpy.run_path(str(ROOT / "scripts/eval/export_anchor_analysis.py"), run_name="__main__")
            exported = json.loads(out.read_text())
            self.assertEqual(exported["cases"][0]["anchors"], values)
            self.assertEqual(exported["cases"][0]["original"], original)
            self.assertEqual(exported["cases"][0]["rewrites"]["candidate"]["text"], original)


if __name__ == "__main__":
    unittest.main()
