"""Emulate the official MRMR T2T knowledge baseline: captions only on the 993 'corpus'-config docs,
raw text (placeholders kept) for the 25,230 'pin_p' distractors. Variant B additionally uses the official
text format (<caption> substitution, query wrapped in <...>). Scores with pytrec_eval."""
import json, csv, collections, re, time, statistics as st
import numpy as np, yaml, pytrec_eval, pyarrow.parquet as pq
from pathlib import Path
from mmrqr.common.embedding import Qwen3Embedder
from mmrqr.common.mrmr_data import load_subset, list_shards, shard_url, open_remote_parquet
from mmrqr.common.text_assembly import doc_text, query_text
from mmrqr.index.captioning import CaptionCache

cfg = yaml.safe_load(open("configs/index.yaml"))
instr = cfg["embedding"]["query_instructions"]["knowledge"]
tpl = cfg["text_assembly"]["image_template"]
cache = CaptionCache(Path("artifacts/captions/Qwen2-VL-2B-Instruct/captions.jsonl"))
corpus, queries, _ = load_subset(Path("data/mrmr"), "knowledge")

# the 993 ids of the official 'corpus' config (gold pool); fall back to qrels ids
try:
    ids = set()
    for s in list_shards("MMB-25", "knowledge", "corpus"):
        f, pf = open_remote_parquet(shard_url("MMB-25", "knowledge", s)); ids |= set(pf.read(columns=["id"]).column("id").to_pylist()); f.close()
    print("official corpus-config ids:", len(ids), flush=True)
except Exception as e:
    print("fallback to qrels ids:", e)
    ids = None
rows = list(csv.reader(open("data/mrmr/knowledge/qrels.tsv"), delimiter="\t")); h = rows[0]
qi = [i for i, x in enumerate(h) if "query" in x][0]; ci = [i for i, x in enumerate(h) if "corpus" in x][0]; si = [i for i, x in enumerate(h) if "score" in x][0]
qrels = collections.defaultdict(dict)
for r in rows[1:]: qrels[r[qi]][r[ci]] = int(r[si])
if ids is None: ids = {r[ci] for r in rows[1:]}

def official_sub(text, images):
    # official: "<image N>" -> "<caption>", captions keyed per image; bare "<image>" not used in knowledge
    def _sub(m):
        n = int(m.group(1)) if m.group(1) else 1
        img = next((im for im in images if int(im["n"]) == n), None)
        cap = cache.captions.get(img["sha1"]) if img else None
        return f"<{cap.strip()}>" if cap else m.group(0)
    return re.sub(r"<image\s*(\d*)>", _sub, text or "", flags=re.I)

variants = {
    "A_asym_ours_format": (lambda r: doc_text(r, cache.captions, tpl) if r["id"] in ids else (r.get("text") or ""),
                           lambda q: query_text(q, cache.captions, tpl)),
    "B_asym_official_format": (lambda r: official_sub(r.get("text"), r.get("images", [])) if r["id"] in ids else (r.get("text") or ""),
                               lambda q: f"<{official_sub(q.get('text'), q.get('images', []))}>"),
}
paper = {"Music":62.8,"Design":62.1,"Art_Theory":74.8,"Art":87.3,"History":76.1,"Sociology":74.0,"Psychology":69.3,"Literature":97.8,"Pharmacy":83.1,"Diagnostics_and_Laboratory_Medicine":34.8,"Clinical_Medicine":47.0,"Basic_Medical_Science":64.0,"Agriculture":69.5,"Geography":76.5,"Chemistry":74.0,"Biology":72.6}
grp = {"Art":["Art","Art_Theory","Design","Music"],"Humanities":["Sociology","Literature","History","Psychology"],"Medicine":["Clinical_Medicine","Diagnostics_and_Laboratory_Medicine","Basic_Medical_Science","Pharmacy"],"Science":["Biology","Chemistry","Geography","Agriculture"]}
emb = Qwen3Embedder("Qwen/Qwen3-Embedding-8B", max_length=2048, batch_size=4)
ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
out = {}
for name, (dfn, qfn) in variants.items():
    t0 = time.time()
    D = emb.encode_docs([dfn(r) for r in corpus]); Q = emb.encode_queries([qfn(q) for q in queries], instr)
    S = Q @ D.T; run = {}
    for qi_, q in enumerate(queries):
        top = np.argpartition(-S[qi_], 100)[:100]; best = {}
        for j in top:
            d = corpus[j]["id"]; best[d] = max(best.get(d, -1e9), float(S[qi_, j]))
        run[q["id"]] = best
    res = ev.evaluate(run); cat = collections.defaultdict(list)
    for q in queries: cat[q.get("category")].append(100 * res[q["id"]]["ndcg_cut_10"])
    per = {c: st.mean(v) for c, v in cat.items()}
    micro = 100 * st.mean(v["ndcg_cut_10"] for v in res.values()); rec = 100 * st.mean(v["recall_100"] for v in res.values())
    macro = st.mean(per[c] for c in paper); g = {k: st.mean(per[c] for c in v) for k, v in grp.items()}
    out[name] = {"micro": micro, "recall100": rec, "macro16": macro, "groups": g, "per_category": per}
    print(f"RESULT {name}: micro={micro:.1f} R@100={rec:.1f} macro16={macro:.1f} mean4={st.mean(g.values()):.1f} groups={ {k: round(v,1) for k,v in g.items()} } ({time.time()-t0:.0f}s)", flush=True)
    for c in sorted(paper, key=lambda c: per[c] - paper[c]): print(f"   {c:38s} paper={paper[c]:5.1f} ours={per[c]:5.1f} delta={per[c]-paper[c]:+5.1f}", flush=True)
json.dump(out, open("results/Qwen2-VL-2B-Instruct/knowledge/official_emulation_8B.json", "w"), indent=1)
print("ALL DONE", flush=True)
