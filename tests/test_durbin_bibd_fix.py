"""Regression tests for the Durbin BIBD fix (task 371).

The Durbin omnibus test and the Durbin/Conover pairwise comparisons must be
computed from the same balanced incomplete block design.  The statistic must
agree with an independent reference implementation to within 1e-9 absolute,
and the result must be invariant to treatment renumbering, block swapping and
to the long/wide representation of the same design.  Designs that cannot
support the test must be rejected with ``ValueError`` rather than returning
meaningless-looking numbers as p-values.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats as ss

import scikit_posthocs as sp
from scikit_posthocs import test_durbin as durbin


# The canonical 3-treatment / 6-block BIBD used by the upstream regression
# suite: each block holds a pair of treatments, each treatment occurs four
# times and every pair co-occurs twice (t=3, b=6, k=2, r=4, lambda=2).
EQUAL_RANK_PAIRS = np.array(
    [
        [1, 2, np.nan],
        [2, 1, np.nan],
        [1, np.nan, 2],
        [2, np.nan, 1],
        [np.nan, 1, 2],
        [np.nan, 2, 1],
    ],
    dtype=float,
)

# Same incidence, one block re-oriented so that rank totals are 5, 7, 6.
UNEQUAL_RANK_PAIRS = EQUAL_RANK_PAIRS.copy()
UNEQUAL_RANK_PAIRS[1, :2] = [1.0, 2.0]

# Conover (1999, p. 391) / NIST Dataplot Durbin BIBD example: the Fano plane
# (t=7, b=7, k=3, r=3, lambda=1); NIST reports T1 = 12.
NIST_FANO = np.array(
    [
        [2, 3, np.nan, 1, np.nan, np.nan, np.nan],
        [np.nan, 3, 1, np.nan, 2, np.nan, np.nan],
        [np.nan, np.nan, 2, 1, np.nan, 3, np.nan],
        [np.nan, np.nan, np.nan, 1, 2, np.nan, 3],
        [3, np.nan, np.nan, np.nan, 1, 2, np.nan],
        [np.nan, 3, np.nan, np.nan, np.nan, 1, 2],
        [3, np.nan, 1, np.nan, np.nan, np.nan, 2],
    ],
    dtype=float,
)


def _independent_durbin_reference(values):
    """Independent Durbin reference via the incidence-covariance quadratic form.

    For a BIBD with untied within-block ranks the centered rank-sum vector d
    has covariance ``(k+1) * lambda * t / 12 * I`` on the treatment contrast
    subspace, so ``T = d'd / c``.  This is derived directly from the random
    permutation of ranks inside each block, independently of the scalar
    Conover/NIST formula used by the package.
    """
    y = np.asarray(values, dtype=float)
    b, t = y.shape
    present = ~np.isnan(y)
    incidence = present.astype(np.int64)
    block_sizes = present.sum(axis=1)
    replications = present.sum(axis=0)
    assert np.all(block_sizes == block_sizes[0])
    assert np.all(replications == replications[0])
    k, r = int(block_sizes[0]), int(replications[0])

    ranks = np.full_like(y, np.nan)
    for i in range(b):
        cols = np.flatnonzero(present[i])
        ranks[i, cols] = ss.rankdata(y[i, cols], method="average")
    rank_sums = np.nansum(ranks, axis=0)

    concurrence = incidence.T @ incidence
    pairwise = concurrence[np.triu_indices(t, 1)]
    assert np.all(pairwise == pairwise[0])
    lam = int(pairwise[0])

    centered = rank_sums - r * (k + 1) / 2.0
    scale = (k + 1) * lam * t / 12.0
    statistic_quadratic = float(centered @ centered / scale)

    # Transcription of the PMCMRplus / NIST scalar formula as a second check.
    A = float(np.nansum(ranks**2))
    C = b * k * (k + 1) ** 2 / 4.0
    D = float(np.sum(rank_sums**2) - r * C)
    statistic_scalar = (t - 1.0) / (A - C) * D
    df_pair = b * k - b - t + 1
    denom = np.sqrt((A - C) * 2 * r / df_pair * (1 - statistic_scalar / (b * (k - 1))))
    pair_p = {}
    for i in range(t):
        for j in range(i + 1, t):
            tv = abs(rank_sums[i] - rank_sums[j]) / denom
            pair_p[(i, j)] = 2.0 * ss.t.sf(tv, df_pair)

    return {
        "statistic_scalar": statistic_scalar,
        "statistic_quadratic": statistic_quadratic,
        "p_value": float(ss.chi2.sf(statistic_scalar, t - 1)),
        "rank_sums": rank_sums,
        "df_pair": df_pair,
        "pair_p": pair_p,
    }


@pytest.mark.parametrize("data", [EQUAL_RANK_PAIRS, UNEQUAL_RANK_PAIRS, NIST_FANO])
def test_statistic_matches_independent_reference_to_one_billionth(data):
    ref = _independent_durbin_reference(data)
    p_value, statistic, df = durbin(data, sort=False)

    # The scalar Conover formula and the covariance quadratic form must agree
    # with each other (same Durbin statistic, two derivations).
    assert abs(ref["statistic_scalar"] - ref["statistic_quadratic"]) < 1e-10
    # Package statistic vs the independent statistical reference: <= 1e-9 abs.
    assert abs(statistic - ref["statistic_scalar"]) <= 1e-9
    assert abs(statistic - ref["statistic_quadratic"]) <= 1e-9
    assert df == data.shape[1] - 1
    assert 0.0 <= p_value <= 1.0
    assert abs(p_value - ref["p_value"]) < 1e-12


def test_published_reference_values():
    # Hard-coded independent reference values (NIST Dataplot / Conover).
    assert_allclose(durbin(EQUAL_RANK_PAIRS)[1], 0.0, atol=1e-9)
    assert_allclose(durbin(UNEQUAL_RANK_PAIRS)[1], 4.0 / 3.0, atol=1e-9)
    assert_allclose(durbin(NIST_FANO)[1], 12.0, atol=1e-9)
    assert_allclose(durbin(UNEQUAL_RANK_PAIRS)[0], np.exp(-2.0 / 3.0), atol=1e-12)


def test_equal_rank_totals_omnibus_and_pairwise_agree():
    """Headline defect: equal within-block rank totals must not produce a
    significant omnibus result while every pairwise test is non-significant."""
    p_value, statistic, df = durbin(EQUAL_RANK_PAIRS)
    assert (p_value, statistic, df) == pytest.approx((1.0, 0.0, 2), abs=1e-12)

    matrix = sp.posthoc_durbin(EQUAL_RANK_PAIRS)
    np.testing.assert_allclose(matrix.values, np.ones((3, 3)), atol=1e-14)
    assert np.all(np.isfinite(matrix.values))


def test_omnibus_and_pairwise_share_design_quantities():
    """For the unequal fixture the pairwise matrix must reproduce the
    NIST/Conover t reference built from the same BIBD counts."""
    ref = _independent_durbin_reference(UNEQUAL_RANK_PAIRS)
    matrix = sp.posthoc_durbin(UNEQUAL_RANK_PAIRS)
    for (i, j), expected_p in ref["pair_p"].items():
        assert matrix.values[i, j] == pytest.approx(expected_p, abs=1e-12)
    expected = np.array(
        [
            [1.0, 0.4069401997057837, 0.667492180832647],
            [0.4069401997057837, 1.0, 0.667492180832647],
            [0.667492180832647, 0.667492180832647, 1.0],
        ]
    )
    assert_allclose(matrix.values, expected, atol=1e-12)


@pytest.mark.parametrize("data", [UNEQUAL_RANK_PAIRS, NIST_FANO])
def test_treatment_renumbering_and_block_swapping_are_invariant(data):
    rng = np.random.default_rng(20261209)
    b, t = data.shape
    treatment_perm = rng.permutation(t)
    block_perm = rng.permutation(b)

    base_p, base_t, _ = durbin(data, sort=False)
    base_matrix = sp.posthoc_durbin(data)

    variants = {
        "renumber_treatments": data[:, treatment_perm],
        "swap_blocks": data[block_perm, :],
        "both": data[np.ix_(block_perm, treatment_perm)],
    }
    for name, variant in variants.items():
        p_value, statistic, _ = durbin(variant, sort=False)
        assert abs(statistic - base_t) <= 1e-12, name
        assert abs(p_value - base_p) <= 1e-12, name
        # Significance decisions at conventional levels are unchanged.
        assert (p_value < 0.05) == (base_p < 0.05), name

        matrix = sp.posthoc_durbin(variant)
        assert np.all(np.isfinite(matrix.values))
        assert_allclose(matrix.values, matrix.values.T, atol=1e-14)
        np.testing.assert_allclose(np.diag(matrix.values), 1.0, atol=1e-14)

    # Treatment renumbering only permutes rows/columns of the pairwise matrix.
    renumbered = sp.posthoc_durbin(data[:, treatment_perm])
    inverse = np.argsort(treatment_perm)
    aligned = renumbered.values[np.ix_(inverse, inverse)]
    assert_allclose(aligned, base_matrix.values, atol=1e-14)

    swapped = sp.posthoc_durbin(data[block_perm, :])
    assert_allclose(swapped.values, base_matrix.values, atol=1e-14)


@pytest.mark.parametrize("data", [EQUAL_RANK_PAIRS, UNEQUAL_RANK_PAIRS, NIST_FANO])
@pytest.mark.parametrize("label_style", ["integer", "string"])
def test_long_and_wide_expressions_give_same_result(data, label_style):
    b, t = data.shape
    if label_style == "integer":
        long = pd.DataFrame(
            [
                {"value": data[i, j], "treatment": j, "block": i, "block_id": i}
                for i in range(b)
                for j in range(t)
                if not np.isnan(data[i, j])
            ]
        )
        labels = list(range(t))
    else:
        long = pd.DataFrame(
            [
                {
                    "value": data[i, j],
                    "treatment": f"T{j}",
                    "block": f"block-{i}",
                    "block_id": i,
                }
                for i in range(b)
                for j in range(t)
                if not np.isnan(data[i, j])
            ]
        )
        labels = [f"T{j}" for j in range(t)]

    wide_p, wide_t, wide_df = durbin(data, sort=False)
    long_p, long_t, long_df = durbin(
        long,
        y_col="value",
        group_col="treatment",
        block_col="block",
        block_id_col="block_id",
        melted=True,
        sort=False,
    )
    assert wide_df == long_df
    assert abs(wide_t - long_t) <= 1e-12
    assert abs(wide_p - long_p) <= 1e-12

    wide_matrix = sp.posthoc_durbin(data)
    long_matrix = sp.posthoc_durbin(
        long,
        y_col="value",
        group_col="treatment",
        block_col="block",
        block_id_col="block_id",
        melted=True,
    ).loc[labels, labels]
    assert_allclose(wide_matrix.values, long_matrix.values, atol=1e-13)


@pytest.mark.parametrize(
    "values",
    [
        # Unequal block sizes.
        [[1, 2, 3], [2, 1, np.nan], [1, np.nan, 2], [np.nan, 2, 1]],
        # Unequal treatment replication.
        [[1, 2, np.nan], [2, 1, np.nan], [1, np.nan, 2]],
        # Equal sizes/replication but non-constant pairwise concurrence.
        [
            [1, 2, np.nan, np.nan],
            [np.nan, 1, 2, np.nan],
            [np.nan, np.nan, 1, 2],
            [2, np.nan, np.nan, 1],
        ],
        np.full((3, 3), np.nan),
        np.empty((0, 3)),
        np.empty((3, 0)),
        np.arange(3).reshape(-1, 1),
        np.full((3, 3), 7.0),  # every block completely tied -> no rank info
    ],
    ids=[
        "unequal-block-sizes",
        "unequal-replication",
        "unequal-concurrence",
        "all-missing",
        "no-blocks",
        "no-treatments",
        "one-treatment",
        "all-blocks-tied",
    ],
)
@pytest.mark.parametrize("function", [durbin, sp.posthoc_durbin])
def test_designs_that_cannot_support_durbin_are_rejected(values, function):
    with pytest.raises(ValueError):
        function(np.asarray(values, dtype=float), sort=False)


def test_duplicate_block_treatment_pair_is_rejected():
    long = pd.DataFrame(
        [
            {"value": EQUAL_RANK_PAIRS[i, j], "treatment": j, "block": i, "block_id": i}
            for i in range(6)
            for j in range(3)
            if not np.isnan(EQUAL_RANK_PAIRS[i, j])
        ]
    )
    duplicated = pd.concat([long, long.iloc[[0]]], ignore_index=True)
    kwargs = dict(
        y_col="value",
        group_col="treatment",
        block_col="block",
        block_id_col="block_id",
        melted=True,
    )
    with pytest.raises(ValueError, match="balanced incomplete block design"):
        durbin(duplicated, **kwargs)
    with pytest.raises(ValueError, match="balanced incomplete block design"):
        sp.posthoc_durbin(duplicated, **kwargs)


@pytest.mark.parametrize("p_adjust", [None, "holm", "bonferroni"])
def test_pairwise_matrix_valid_for_bibd_with_adjustment(p_adjust):
    matrix = sp.posthoc_durbin(NIST_FANO, p_adjust=p_adjust)
    values = matrix.to_numpy()
    assert values.shape == (7, 7)
    assert np.all(np.isfinite(values))
    assert ((values >= 0.0) & (values <= 1.0)).all()
    assert_allclose(values, values.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(values), 1.0, atol=1e-14)


def test_inputs_are_not_mutated():
    data = UNEQUAL_RANK_PAIRS.copy()
    original = data.copy()
    durbin(data, sort=True)
    sp.posthoc_durbin(data, sort=True)
    np.testing.assert_array_equal(data, original)
