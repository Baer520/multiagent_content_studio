from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StudioConfig:
    root_dir: Path
    index_dir: Path
    default_top_k: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 160

    @classmethod
    def default(cls) -> "StudioConfig":
        root = Path.cwd()
        return cls(root_dir=root, index_dir=root / "data" / "indexes")
