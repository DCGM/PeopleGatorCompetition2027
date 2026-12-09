"""Load ground truth, predictions and identities from a directory or a zip.

Layout, with everything at the top level (no enclosing folder)::

    metadata.jsonl                      (identities; ground truth / data only)
    <document_id>/<page_id>.jsonl       (one file per page, one box per line)

Every loaded box keeps the file and line it came from, so results can be traced back.
"""

import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import override
from uuid import UUID

from pydantic import ValidationError

from peoplegator_competition.io.records import (
    BoxRecord,
    GroundTruthRecord,
    IdentityRecord,
    PredictionRecord,
    Record,
)

METADATA_FILE = "metadata.jsonl"
PAGE_SUFFIX = ".jsonl"
PAGE_PATH_PARTS = 2


@dataclass(frozen=True, slots=True, order=True)
class PageKey:
    """Identifies one page: ``document_id/page_id``."""

    document_id: UUID
    page_id: UUID

    @override
    def __str__(self) -> str:
        return f"{self.document_id}/{self.page_id}"


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Where a record came from: a file inside the dataset, and a 1-based line number."""

    file: str
    line: int

    @override
    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass(frozen=True, slots=True)
class Annotation[R: Record]:
    """A parsed record together with its source."""

    record: R
    source: SourceRef


@dataclass(frozen=True, slots=True)
class PageAnnotations[R: BoxRecord]:
    """All boxes of one page file, in file order."""

    page: PageKey
    file: str
    boxes: tuple[Annotation[R], ...]


type Pages[R: BoxRecord] = Mapping[PageKey, PageAnnotations[R]]
type GroundTruth = Pages[GroundTruthRecord]
type Predictions = Pages[PredictionRecord]
type Identities = Mapping[int, Annotation[IdentityRecord]]


class DataFormatError(ValueError):
    """A file or line does not follow the competition format."""

    def __init__(self, where: str, problem: str) -> None:
        super().__init__(f"{where}: {problem}")
        self.where = where
        self.problem = problem


class MissingFileError(DataFormatError):
    """A file the format requires is not there."""


# ---------------------------------------------------------------------------
# Reading files from a directory or a zip
# ---------------------------------------------------------------------------


def _iter_files(root: Path) -> Iterator[tuple[PurePosixPath, str]]:
    """Yield ``(relative path, text)`` for every ``.jsonl`` file under ``root``."""
    if root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as archive:
            for info in archive.infolist():
                name = PurePosixPath(info.filename)
                if info.is_dir() or name.suffix != PAGE_SUFFIX or _is_hidden(name):
                    continue
                yield name, archive.read(info).decode("utf-8")
    elif root.is_dir():
        for path in sorted(root.rglob(f"*{PAGE_SUFFIX}")):
            name = PurePosixPath(path.relative_to(root).as_posix())
            if path.is_file() and not _is_hidden(name):
                yield name, path.read_text(encoding="utf-8")
    else:
        raise DataFormatError(str(root), "not a directory or a zip file")


def _is_hidden(name: PurePosixPath) -> bool:
    return any(part.startswith((".", "__MACOSX")) for part in name.parts)


def _parse_lines[R: Record](model: type[R], file: str, text: str) -> Iterator[Annotation[R]]:
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        source = SourceRef(file, number)
        try:
            record = model.model_validate_json(line)
        except ValidationError as error:
            raise DataFormatError(str(source), _describe(error)) from error
        yield Annotation(record, source)


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'line'}: {e['msg']}" for e in error.errors()
    )


def _page_key(name: PurePosixPath) -> PageKey:
    try:
        return PageKey(UUID(name.parts[0]), UUID(name.stem))
    except ValueError as error:
        raise DataFormatError(str(name), "document_id and page_id must be UUIDs") from error


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _load_pages[R: BoxRecord](root: Path, model: type[R]) -> dict[PageKey, PageAnnotations[R]]:
    pages: dict[PageKey, PageAnnotations[R]] = {}
    for name, text in _iter_files(root):
        if name == PurePosixPath(METADATA_FILE):
            continue
        if len(name.parts) != PAGE_PATH_PARTS:
            raise DataFormatError(str(name), "expected document_id/page_id.jsonl")
        key = _page_key(name)
        file = str(name)
        pages[key] = PageAnnotations(key, file, tuple(_parse_lines(model, file, text)))
    return dict(sorted(pages.items()))


def load_ground_truth(root: Path) -> dict[PageKey, PageAnnotations[GroundTruthRecord]]:
    """Load every ground-truth page file under ``root`` (a directory or a zip)."""
    return _load_pages(root, GroundTruthRecord)


def load_predictions(root: Path) -> dict[PageKey, PageAnnotations[PredictionRecord]]:
    """Load every page file of a submission under ``root`` (a directory or a zip)."""
    return _load_pages(root, PredictionRecord)


def load_identities(root: Path) -> dict[int, Annotation[IdentityRecord]]:
    """Load ``metadata.jsonl``: from a dataset directory or zip, or the file itself."""
    if root.is_file() and root.name == METADATA_FILE:
        file, text = METADATA_FILE, root.read_text(encoding="utf-8")
    else:
        found = [text for name, text in _iter_files(root) if name == PurePosixPath(METADATA_FILE)]
        if not found:
            raise MissingFileError(str(root), f"no {METADATA_FILE} at the top level")
        file, text = METADATA_FILE, found[0]

    identities: dict[int, Annotation[IdentityRecord]] = {}
    for item in _parse_lines(IdentityRecord, file, text):
        if item.record.id in identities:
            first = identities[item.record.id].source
            raise DataFormatError(str(item.source), f"duplicate id {item.record.id} (see {first})")
        identities[item.record.id] = item
    return identities


# ---------------------------------------------------------------------------
# Known and hidden identities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdentitySplit:
    """All people of the ground truth, split into known and hidden.

    * ``all``: the ground truth's own ``metadata.jsonl``, listing every person.
    * ``known``: the public ``metadata.jsonl`` given to participants with the test data.
    * hidden: everyone in ``all`` who is not in ``known``; participants must discover them.
    """

    all: Identities
    known: Identities

    @property
    def known_ids(self) -> frozenset[int]:
        return frozenset(self.known)

    @property
    def hidden_ids(self) -> frozenset[int]:
        return frozenset(self.all) - self.known_ids


def split_identities(all_identities: Identities, known: Identities) -> IdentitySplit:
    """Check that every known person is also in the ground truth, and split."""
    for identity_id, item in known.items():
        if identity_id not in all_identities:
            raise DataFormatError(
                str(item.source), f"id {identity_id} is not in the ground-truth metadata"
            )
    return IdentitySplit(all_identities, known)


def check_ground_truth_ids(ground_truth: GroundTruth, identities: IdentitySplit) -> None:
    """Every ground-truth box must belong to a person listed in the ground-truth metadata."""
    for page in ground_truth.values():
        for box in page.boxes:
            if box.record.id not in identities.all:
                raise DataFormatError(
                    str(box.source), f"id {box.record.id} is not in the ground-truth metadata"
                )
