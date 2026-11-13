#!/usr/bin/env python
"""Prepare and score a blinded manual short-expansion pilot. All paths are explicit.

Prepare/export need only Python's standard library. Evaluation uses eval_stage2.py
on the team's evaluation machine. Do not inspect gold documents while editing.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prepare(args):
    queries = read_jsonl(args.queries)
    if len({str(q['id']) for q in queries}) != len(queries):
        raise ValueError("duplicate query IDs")
    if not 1 <= args.n <= len(queries):
        raise ValueError("sample size must be between 1 and the number of queries")
    selected = random.Random(args.seed).sample(sorted(queries, key=lambda q: str(q['id'])), args.n)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"subset": args.subset, "seed": args.seed, "max_words": args.max_words,
                "queries": str(args.queries.resolve()), "query_ids": [str(q['id']) for q in selected],
                "rule": "At most the specified number of words. Use neutral retrieval terms justified by the question/image. "
                        "Keep material, component, and construction specifics when relevant. "
                        "No unsupported measurements, diagnoses, answers, or gold-document inspection. "
                        "Leave expansion empty if no useful addition is justified; explain in notes."}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_jsonl(args.out / 'worksheet.jsonl', [
        {"query_id": str(q['id']), "question": q['text'],
         "images": [{**im, "path": str((args.queries.parent / im['path']).resolve())}
                    if im.get('path') and not Path(im['path']).is_absolute() else im
                    for im in q.get('images', [])],
         "expansion": "", "reviewed": False, "notes": ""} for q in selected])
    print(f"Created {args.out / 'worksheet.jsonl'} ({args.n} queries). Follow manifest.json's editing rule.")


def export(args):
    manifest = json.loads((args.work / 'manifest.json').read_text())
    rows = read_jsonl(args.work / 'worksheet.jsonl')
    ids = [r['query_id'] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(manifest['query_ids']):
        raise ValueError("worksheet IDs differ from the fixed sample")
    for r in rows:
        if r.get('reviewed') is not True:
            raise ValueError(f"{r['query_id']}: mark reviewed=true after editing")
        if not isinstance(r.get('expansion'), str) or len(r['expansion'].split()) > manifest['max_words']:
            raise ValueError(f"{r['query_id']}: expansion exceeds word limit or is not text")
        if not r['expansion'].strip() and not r.get('notes', '').strip():
            raise ValueError(f"{r['query_id']}: explain an empty expansion in notes")
    destination = args.work / 'rewrites'
    destination.mkdir(exist_ok=True)
    write_jsonl(destination / f"{manifest['subset']}.jsonl",
                [{"query_id": r['query_id'], "text": r['expansion'].strip()} for r in rows])
    print(f"Exported {destination}; empty expansions deliberately fall back to the original query.")


def report(args):
    from compare_query_metrics import compare
    manifest = json.loads((args.work / 'manifest.json').read_text())
    ids = set(manifest['query_ids'])
    metrics = []
    for path in (args.original, args.current, args.short):
        m = json.loads(path.read_text())
        if not ids <= set(m['per_query']):
            raise ValueError(f"{path}: selected queries missing")
        m['per_query'] = {q: m['per_query'][q] for q in sorted(ids)}
        metrics.append(m)
    if metrics[0].get('rewrite_mode') is not None:
        raise ValueError('original metrics must use original queries')
    if any(m.get('rewrite_mode') != 'append' for m in metrics[1:]):
        raise ValueError('current and short metrics must use append mode')
    result = {"manifest": manifest, "comparisons": {}}
    lines = ['# Short neutral expansion pilot', '',
             'Exploratory manual ablation on a fixed random sample; nDCG@10 differences are points (x100).', '',
             '| Comparison | Difference [95% CI] | Wins | Losses | Ties |',
             '|---|---:|---:|---:|---:|']
    for label, a, b in [('Current − original', 0, 1), ('Short − original', 0, 2), ('Short − current', 1, 2)]:
        r, rows = compare(metrics[a], metrics[b], 'ndcg_cut_10', 4000, manifest['seed'])
        result['comparisons'][label] = {"summary": r, "per_query": rows}
        lo, hi = r['delta_ci95']
        lines.append(f"| {label} | {100*r['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | "
                     f"{r['expanded_wins']} | {r['original_wins']} | {r['ties']} |")
    lines += ['', 'Manual rewriting changes wording, length, and possibly correctness together. '
              'These results do not isolate length or demonstrate a trained model improvement.', '']
    (args.work / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.work / 'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--queries', type=Path, required=True)
    prep.add_argument('--subset', required=True)
    prep.add_argument('--n', type=int, default=20)
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--max-words', type=int, default=30)
    prep.add_argument('--out', type=Path, required=True)
    exp = commands.add_parser('export')
    exp.add_argument('--work', type=Path, required=True)
    rep = commands.add_parser('report')
    rep.add_argument('--work', type=Path, required=True)
    for name in ('original', 'current', 'short'):
        rep.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.command == 'prepare' and args.max_words <= 0:
        p.error('--max-words must be positive')
    {'prepare': prepare, 'export': export, 'report': report}[args.command](args)


if __name__ == '__main__':
    main()
