"""Preflight a complete set of targets and commit each finished file separately."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

MaybePath = str | Path | None


def validate_targets(inputs: Iterable[MaybePath], outputs: Iterable[MaybePath]) -> None:
    # Resolve missing names through symlinked parents and catch existing hard links.
    names: dict[Path, Path] = {}
    inodes: dict[tuple[int, int], Path] = {}
    for writing, paths in ((False, inputs), (True, outputs)):
        for item in paths:
            if item is None:
                continue
            path = Path(item)
            key = path.resolve()
            other = names.get(key)
            names[key] = path
            if path.exists():
                stat = path.stat()
                inode = (stat.st_dev, stat.st_ino)
                other = other or inodes.get(inode)
                inodes[inode] = path
            if writing and other is not None:
                raise ValueError(f"Output {path} conflicts with {other}")
            if writing and (path.is_symlink() or (path.exists() and not path.is_file())):
                raise ValueError(f"Output must be a regular file: {path}")


@contextmanager
def staged_file(destination: str | Path) -> Iterator[Path]:
    """Keep the previous version until the new file closes successfully."""
    path = Path(destination)
    validate_targets([], [path])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".halation-") as staging:
        candidate = Path(staging) / path.name
        yield candidate
        if not candidate.stat().st_size:
            raise RuntimeError(f"Empty output for {path}")
        candidate.replace(path)
