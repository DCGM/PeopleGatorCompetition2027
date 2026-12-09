import zipfile
from pathlib import Path
from uuid import UUID

import pytest

from demo import DOCUMENT, IDENTITIES, PAGE, write_jsonl
from peoplegator_competition.io import (
    DataFormatError,
    PageKey,
    SourceRef,
    load_ground_truth,
    load_identities,
    load_predictions,
    split_identities,
)

KEY = PageKey(UUID(DOCUMENT), UUID(PAGE))


def zip_dir(root: Path, target: Path) -> Path:
    with zipfile.ZipFile(target, "w") as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    return target


def test_load_ground_truth_keeps_types_and_sources(gt_dir: Path) -> None:
    pages = load_ground_truth(gt_dir)
    assert list(pages) == [KEY]
    boxes = pages[KEY].boxes
    assert len(boxes) == 12
    assert boxes[1].record.type == "mention"
    assert boxes[1].source == SourceRef(f"{DOCUMENT}/{PAGE}.jsonl", 2)


def test_load_identities(gt_dir: Path, public_metadata: Path) -> None:
    every = load_identities(gt_dir)
    assert sorted(every) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert every[6].record.name == "Ján Kollár"
    split = split_identities(every, load_identities(public_metadata))
    assert split.known_ids == {1, 2, 3, 4, 5, 6}
    assert split.hidden_ids == {7, 8}


def test_known_ids_must_be_in_the_ground_truth_metadata(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "gt" / "metadata.jsonl", IDENTITIES[:2])
    write_jsonl(tmp_path / "public" / "metadata.jsonl", IDENTITIES[:3])
    with pytest.raises(DataFormatError, match="id 3 is not in the ground-truth metadata"):
        _ = split_identities(load_identities(tmp_path / "gt"), load_identities(tmp_path / "public"))


def test_directory_and_zip_load_the_same(gt_dir: Path, pred_dir: Path, tmp_path: Path) -> None:
    assert load_predictions(zip_dir(pred_dir, tmp_path / "pred.zip")) == load_predictions(pred_dir)
    assert load_identities(zip_dir(gt_dir, tmp_path / "gt.zip")) == load_identities(gt_dir)


def test_bad_line_names_file_and_line(tmp_path: Path) -> None:
    write_jsonl(tmp_path / DOCUMENT / f"{PAGE}.jsonl", [{"id": 1, "top": 0, "left": 0}])
    with pytest.raises(DataFormatError) as error:
        _ = load_predictions(tmp_path)
    assert error.value.where == f"{DOCUMENT}/{PAGE}.jsonl:1"
    assert "height" in error.value.problem


def test_prediction_must_not_have_extra_keys(tmp_path: Path) -> None:
    row = {"id": 1, "top": 0, "left": 0, "height": 1, "width": 1, "type": "face"}
    write_jsonl(tmp_path / DOCUMENT / f"{PAGE}.jsonl", [row])
    with pytest.raises(DataFormatError, match="type"):
        _ = load_predictions(tmp_path)


def test_page_names_must_be_uuids(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "doc" / "page.jsonl", [])
    with pytest.raises(DataFormatError, match="UUID"):
        _ = load_predictions(tmp_path)
