# Expansion review provenance

All 20 worksheet images were visually inspected by the Codex assistant. Expansions
were written from the supplied questions and images, with a maximum of 30
whitespace-separated words (actual maximum: 18). Source question text, image
metadata, query IDs, and sample order were preserved. Image paths still point to
the original Sol locations; the local images are extracted copies for review.

The method is AI-assisted, image-informed neutral expansion, not human-only
annotation and not trained model output. The assistant had previously seen the
aggregate comparison and individual failure examples for sampled query IDs 35 and
77. The sample is therefore exploratory, not a blinded or held-out evaluation.
Gold passages and relevance labels were not used to write these expansions.

Numeric stress legend endpoints were not treated as actual peak values or as
evidence of structural failure. Drawing dimensions were used as retrieval terms
without deciding rule compliance. For query 19, 1201.31 mm is a vertical dimension
to a wheel-center reference, not an asserted height above ground. Similar queries
may deliberately receive identical expansions where their justified search
concepts coincide.

The exported file `rewrites/design.jsonl` contains the completed expansions in
the existing evaluator's format. Use append mode. Freeze this version before
scoring and report the pilot using the original fixed sample's manifest.
