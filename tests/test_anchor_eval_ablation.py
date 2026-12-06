"""Run the real evaluation entry point against CPU fixtures, with model/data adapters stubbed."""
import argparse
import contextlib
import io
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

class AnchorEvalAblationTests(unittest.TestCase):
    def test_condition_wiring_output_isolation_and_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = 'FEMA flood zone insurance'
            rewrites = ['General storm protection coverage', 'FEMA storm protection coverage',
                        'Federal flood zone insurance', 'FEMA flood risk coverage']
            queries = [dict(id=str(i), text=original, images=[]) for i in range(4)]
            inputs, anchors = root / 'inputs', root / 'anchors'
            inputs.mkdir(); anchors.mkdir()
            data = ''.join(json.dumps(dict(query_id=str(i), text=t))+'\n' for i,t in enumerate(rewrites)).encode()
            (inputs/'fixture.jsonl').write_bytes(data)
            (anchors/'fixture.jsonl').write_text(''.join(json.dumps(dict(query_id=str(i),
                source_sha256=query_sha256(original), anchors=dict(rare_terms=[], entities=['FEMA'], numerics=[])))+'\n'
                for i in range(4)))
            cfg = dict(paths=dict(results_dir=root/'original'), embedding=dict(model='fixture'),
                captioning=dict(model='fixture'), text_assembly=dict(image_template='fixture'),
                evaluation=dict(metrics=['ndcg_cut_10','recall_100'],top_k=100),anchor_guard=dict(max_edit_ratio=.5))
            def parser(doc):
                p=argparse.ArgumentParser(description=doc)
                p.add_argument('--subset',nargs='+'); p.add_argument('--limit',type=int)
                return p
            class Layout:
                captioner=embedder='fixture'
                captions_file=root/'captions.jsonl'
                def __init__(self,*a): pass
                def bm25_index_dir(self,subset): return root/'index'
            captured=[]
            class Retriever:
                def __init__(self,*a): pass
                def search(self,qids,texts,k):
                    captured.append(texts)
                    return {qid:{'doc':1.} for qid in qids}
            adapters={
                'mmrqr.common.cli':dict(common_parser=parser,resolve=lambda a:(cfg,['fixture'],root,root)),
                'mmrqr.common.config':dict(REPO_ROOT=root,ArtifactLayout=Layout),
                'mmrqr.common.embedding':dict(Qwen3Embedder=lambda *a,**k:self.fail('model loaded')),
                'mmrqr.common.evaluation':dict(load_qrels=lambda p:{str(i):{'doc':1} for i in range(4)},
                    evaluate=lambda run,*a:{q:dict(ndcg_cut_10=1.,recall_100=1.) for q in run},
                    mean_by_category=lambda *a:{'all':dict(n_queries=4,ndcg_cut_10=1.,recall_100=1.)},
                    save_json=lambda v,p:Path(p).write_text(json.dumps(v)),write_run=lambda *a:None),
                'mmrqr.common.mrmr_data':dict(load_subset=lambda *a:([],queries,root/'qrels')),
                'mmrqr.common.text_assembly':dict(query_text=lambda q,*a:q['text']),
                'mmrqr.index.captioning':dict(CaptionCache=lambda p:types.SimpleNamespace(captions={})),
                'mmrqr.index.retrieval':dict(BM25Retriever=Retriever,DenseRetriever=Retriever)}
            modules={}
            for name,members in adapters.items():
                m=types.ModuleType(name); m.__dict__.update(members); modules[name]=m
            base=['eval_stage2.py','--subset','fixture','--retriever','bm25','--rewrites',str(inputs),
                  '--anchors',str(anchors),'--rewrite-mode','guarded']
            def run(extra):
                with patch.dict(sys.modules,modules),patch.object(sys,'argv',base+extra),contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_path(str(ROOT/'scripts/eval/eval_stage2.py'),run_name='__main__')
            for checks,accepted in dict(both=[3],anchors=[1,3],edit=[2,3],none=[0,1,2,3]).items():
                with self.subTest(checks=checks):
                    run(['--guard-checks',checks,'--rewrite-results-dir',str(root/'output')])
                    self.assertEqual(captured[-1],[rewrites[i] if i in accepted else original for i in range(4)])
                    folder='eval-guarded' if checks=='both' else f'eval-guarded-{checks}'
                    result=json.loads((root/'output'/folder/'fixture/bm25/metrics.json').read_text())
                    self.assertEqual(result['guardrail']['checks'],checks)
                    self.assertEqual(result['guardrail']['rewrites_used'],len(accepted))
                    self.assertEqual(result['rewrites'],str(inputs))
            run([])
            result=json.loads((inputs/'eval-guarded/fixture/bm25/metrics.json').read_text())
            self.assertEqual(result['guardrail']['checks'],'both')
            self.assertEqual(result['guardrail']['rewrites_used'],1)
            self.assertEqual((inputs/'fixture.jsonl').read_bytes(),data)

            cfg['anchor_guard']['checks']='anchors'
            run([])
            configured=json.loads((inputs/'eval-guarded-anchors/fixture/bm25/metrics.json').read_text())
            self.assertEqual(configured['guardrail']['rewrites_used'],2)
            invalid_commands = [
                base[:-1]+['replace','--guard-checks','anchors'],
                base+['--guard-checks','typo'],
                ['eval_stage2.py','--rewrite-results-dir',str(root/'invalid')],
            ]
            for argv in invalid_commands:
                with self.subTest(argv=argv), patch.dict(sys.modules,modules), patch.object(sys,'argv',argv), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        runpy.run_path(str(ROOT/'scripts/eval/eval_stage2.py'),run_name='__main__')
                    self.assertEqual(error.exception.code,2)
            self.assertFalse((root/'invalid').exists())
