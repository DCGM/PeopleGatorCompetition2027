import numpy as np
import pytest

from peoplegator_competition.core import (
    Averaging,
    BoxShapeError,
    Counts,
    HungarianMatcher,
    as_box_array,
    average_f1,
    average_over_units,
    iou_matrix,
    total,
)


def test_iou_of_identical_disjoint_and_half_overlapping_boxes() -> None:
    a = as_box_array([(0, 0, 10, 10)])
    b = as_box_array([(0, 0, 10, 10), (20, 20, 10, 10), (0, 5, 10, 10)])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 0.0, 50 / 150]])


def test_iou_with_no_boxes_has_the_right_shape() -> None:
    assert iou_matrix(as_box_array([]), as_box_array([(0, 0, 1, 1)])).shape == (0, 1)


def test_iou_rejects_wrong_shape() -> None:
    with pytest.raises(BoxShapeError):
        _ = iou_matrix(np.zeros((2, 3)), np.zeros((1, 4)))


def test_matcher_maximises_total_score() -> None:
    # Greedy would take (0, 0) = 0.9 and leave row 1 with nothing; optimal is 0.8 + 0.8.
    scores = np.array([[0.9, 0.8], [0.8, 0.0]])
    assert HungarianMatcher().match(scores, threshold=0.0).pairs() == [(0, 1, 0.8), (1, 0, 0.8)]


def test_matcher_threshold_excludes_weak_pairs() -> None:
    scores = np.array([[0.4, 0.0], [0.0, 0.7]])
    matching = HungarianMatcher().match(scores, threshold=0.5)
    assert matching.pairs() == [(1, 1, 0.7)]
    assert matching.unmatched_rows().tolist() == [0]
    assert matching.unmatched_cols().tolist() == [0]


def test_counts_f1() -> None:
    assert Counts(correct=4, wrong=1, missed=2).f1 == pytest.approx(8 / 11)
    assert Counts().f1 == 0.0


def test_micro_and_macro_average() -> None:
    by_label = {"face": Counts(4, 1, 2), "mention": Counts(5, 1, 1), "unused": Counts()}
    assert average_f1(by_label, Averaging.MICRO) == pytest.approx(18 / 23)
    assert average_f1(by_label, Averaging.MACRO) == pytest.approx((8 / 11 + 10 / 12) / 2)


def test_total_sums_per_label() -> None:
    pages = [{"face": Counts(1, 0, 1)}, {"face": Counts(2, 1, 0), "mention": Counts(1, 0, 0)}]
    assert total(pages) == {"face": Counts(3, 1, 1), "mention": Counts(1, 0, 0)}


def test_average_over_units_micro_pools_and_macro_weighs_units_equally() -> None:
    big = {"face": Counts(9, 0, 1)}  # F1 = 18 / 19
    small = {"face": Counts(0, 0, 1)}  # F1 = 0
    empty = {"face": Counts()}  # nothing to count: left out of the macro mean
    units = [big, small, empty]
    assert average_over_units(units, Averaging.MICRO, Averaging.MICRO) == pytest.approx(18 / 20)
    assert average_over_units(units, Averaging.MACRO, Averaging.MICRO) == pytest.approx(9 / 19)


def test_matcher_breaks_ties_by_row_then_column_order() -> None:
    # Every assignment has the same total; the first row takes the first column.
    scores = np.ones((3, 3))
    assert [(r, c) for r, c, _ in HungarianMatcher().match(scores, threshold=0.0).pairs()] == [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    # Only optimal assignments are considered: row 0 must leave column 0 to row 1.
    scores = np.array([[1.0, 1.0], [1.0, 0.0]])
    assert [(r, c) for r, c, _ in HungarianMatcher().match(scores, threshold=0.0).pairs()] == [
        (0, 1),
        (1, 0),
    ]


def test_matcher_result_does_not_depend_on_solver_order() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        # Integer scores make ties common; the result must be the same for any permutation
        # that keeps the row and column order (i.e. only the matrix contents decide).
        scores = rng.integers(0, 3, size=(5, 6)).astype(np.float64)
        first = HungarianMatcher().match(scores, threshold=1.0).pairs()
        again = HungarianMatcher().match(scores.copy(), threshold=1.0).pairs()
        assert first == again
        total = sum(s for _, _, s in first)
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        rows, cols = linear_sum_assignment(np.where(scores >= 1.0, scores, 0.0), maximize=True)
        assert total == pytest.approx(float(np.where(scores >= 1.0, scores, 0.0)[rows, cols].sum()))
