"""Standard-library checks for the manual ablation workflow."""
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/eval/short_expansion_ablation.py'
spec = importlib.util.spec_from_file_location('short_ablation', SCRIPT)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


class ShortExpansionTests(unittest.TestCase):
    def test_fixed_sample_hides_labels_and_export_requires_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queries = root / 'queries.jsonl'
            ablation.write_jsonl(queries, [
                {'id': str(i), 'text': '6061 aluminum mount <image>',
                 'answer': 'SECRET GOLD ANSWER', 'images': [{'path': 'images/a.png'}]}
                for i in range(10)])
            args = argparse.Namespace(queries=queries, subset='design', n=4,
                                      seed=42, max_words=3, out=root / 'work')
            ablation.prepare(args)
            first = ablation.read_jsonl(args.out / 'worksheet.jsonl')
            self.assertNotIn('SECRET', (args.out / 'worksheet.jsonl').read_text())
            self.assertEqual(len(first), 4)
            self.assertEqual(first[0]['images'][0]['path'], str((root / 'images/a.png').resolve()))
            with self.assertRaises(ValueError):
                ablation.export(argparse.Namespace(work=args.out))
            args.out = root / 'second'
            ablation.prepare(args)
            self.assertEqual(first, ablation.read_jsonl(args.out / 'worksheet.jsonl'))
            for row in first:
                row.update(reviewed=True, expansion='aluminum mount strength')
            ablation.write_jsonl(args.out / 'worksheet.jsonl', first)
            ablation.export(argparse.Namespace(work=args.out))
            exported = ablation.read_jsonl(args.out / 'rewrites/design.jsonl')
            self.assertEqual([r['query_id'] for r in exported], [r['query_id'] for r in first])
            first[0]['expansion'] = 'too many words in this expansion'
            ablation.write_jsonl(args.out / 'worksheet.jsonl', first)
            with self.assertRaises(ValueError):
                ablation.export(argparse.Namespace(work=args.out))

    def test_export_rejects_changed_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work / 'manifest.json').write_text(json.dumps({'query_ids': ['a'], 'max_words': 30}))
            ablation.write_jsonl(work / 'worksheet.jsonl', [{'query_id': 'b', 'reviewed': True, 'expansion': 'mount'}])
            with self.assertRaises(ValueError):
                ablation.export(argparse.Namespace(work=work))


if __name__ == '__main__':
    unittest.main()
