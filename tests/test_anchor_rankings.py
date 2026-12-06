"""Fixed-source selection must preserve order and cannot reward a fallback."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('compose_guard_rankings', ROOT/'scripts/eval/compose_guard_rankings.py')
compose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compose)


class FixedRankTests(unittest.TestCase):
    def snapshot(self, text='Federal flood zone insurance'):
        return dict(settings=dict(max_edit_ratio=.5), cases=[dict(query_id='0',
            original='FEMA flood zone insurance', anchors=dict(rare_terms=[], entities=['FEMA'], numerics=[]),
            rewrites=dict(candidate=dict(text=text)))])

    def test_fallback_preserves_original_despite_better_rewrite_ranking(self):
        original, rewrite = {'0': ['wrong', 'gold']}, {'0': ['gold', 'wrong']}
        selected, decisions = compose.select_rankings(self.snapshot(), 'candidate', 'anchors', original, rewrite)
        self.assertEqual(selected, original)
        self.assertEqual(decisions['0']['source'], 'original')
        selected['0'].reverse()
        self.assertEqual(original['0'], ['wrong', 'gold'])

    def test_only_enabled_checks_control_source_selection(self):
        original, rewrite = {'0': ['a', 'b']}, {'0': ['b', 'a']}
        fixtures = [('Federal flood zone insurance', {'none', 'edit'}),
                    ('FEMA storm protection coverage', {'none', 'anchors'}),
                    ('General storm protection coverage', {'none'}),
                    ('FEMA flood risk coverage', {'none', 'anchors', 'edit', 'both'})]
        for text, accepted in fixtures:
            for checks in ('none', 'anchors', 'edit', 'both'):
                with self.subTest(text=text, checks=checks):
                    selected, _ = compose.select_rankings(self.snapshot(text), 'candidate', checks, original, rewrite)
                    self.assertEqual(selected, rewrite if checks in accepted else original)

    def test_missing_output_uses_original_even_without_checks(self):
        for checks in ('none', 'anchors', 'edit', 'both'):
            selected, decisions = compose.select_rankings(self.snapshot(None), 'candidate', checks, {'0':['a']}, {'0':['b']})
            self.assertEqual(selected, {'0':['a']})
            self.assertEqual(decisions['0']['reason'], 'missing_rewrite')

    def test_selection_refuses_wrong_coverage_or_unknown_condition(self):
        with self.assertRaisesRegex(ValueError, 'coverage'):
            compose.select_rankings(self.snapshot(), 'candidate', 'both', {'0':['a']}, {'other':['b']})
        with self.assertRaisesRegex(ValueError, 'unknown'):
            compose.select_rankings(self.snapshot(), 'candidate', 'typo', {'0':['a']}, {'0':['b']})

    def test_explicit_ranks_survive_rounded_similarity_ties(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'run.trec'
            path.write_text('0 Q0 z 2 0.500000 tag\n0 Q0 a 1 0.500000 tag\n')
            ranked = compose.read_rankings(path, {'0'}, 2)
            self.assertEqual(ranked, {'0':['a','z']})
            self.assertEqual(compose.rank_scores(ranked), {'0':{'a':2.,'z':1.}})

    def test_invalid_rankings_are_rejected(self):
        fixtures = ['0 Q0 a 1 0.5 tag\n',
            '0 Q0 a 1 0.5 tag\n0 Q0 a 2 0.4 tag\n',
            '0 Q0 a 1 0.5 tag\n0 Q0 b 1 0.4 tag\n',
            '0 Q0 a 1 nan tag\n0 Q0 b 2 0.4 tag\n',
            '0 Q0 a 1 0.4 tag\n0 Q0 b 2 0.5 tag\n',
            'other Q0 a 1 0.5 tag\nother Q0 b 2 0.4 tag\n',
            '0 too few fields\n']
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'run.trec'
            for text in fixtures:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    path.write_text(text)
                    compose.read_rankings(path, {'0'}, 2)

    def test_source_metrics_must_reproduce_from_rankings(self):
        scores = {'0':dict(ndcg_cut_10=.5, recall_100=1.)}
        compose.verify_source({'per_query':scores}, scores, {'0'})
        for value in (0., float('nan'), 1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compose.verify_source({'per_query':{'0':dict(ndcg_cut_10=value, recall_100=1.)}}, scores, {'0'})
        with self.assertRaisesRegex(ValueError, 'coverage'):
            compose.verify_source({'per_query':scores}, {}, {'0'})


if __name__ == '__main__':
    unittest.main()
