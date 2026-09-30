"""Package layering: index/train/rewrite may import common; train and rewrite never import each other;
common imports nothing from the other layers."""

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "mmrqr"
IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.MULTILINE)

FORBIDDEN = {
    "common": {"index", "train", "rewrite"},
    "index": {"train", "rewrite"},
    "train": {"rewrite"},
    "rewrite": {"train"},
}


def _imports(path: Path) -> set[str]:
    return set(IMPORT_RE.findall(path.read_text()))


def test_layering():
    violations = []
    for layer, banned in FORBIDDEN.items():
        for py in (PKG / layer).rglob("*.py"):
            for mod in _imports(py):
                for other in banned:
                    if mod.startswith(f"mmrqr.{other}") or mod.startswith(f"..{other}") or mod == f".{other}":
                        violations.append(f"{py.relative_to(PKG)} imports {mod}")
    assert not violations, "\n".join(violations)
