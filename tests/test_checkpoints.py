"""Leak rules of bosch_analysis.checkpoints on a tiny fake line (no Kaggle data needed).

    python -m pytest tests/test_checkpoints.py
"""

import numpy as np
import pandas as pd

from bosch_analysis.checkpoints import cutoffs, station_block, station_times

DATE_GROUPS = {
    "L0_S0": ["L0_S0_D1"], "L2_S26": ["L2_S26_D1"],
    "L3_S29": ["L3_S29_D1", "L3_S29_D2"], "L3_S33": ["L3_S33_D1"], "L3_S37": ["L3_S37_D1"],
}
NUMERIC_GROUPS = {"L0_S0": ["L0_S0_F1"], "L2_S26": ["L2_S26_F1"], "L3_S29": ["L3_S29_F1"],
                  "L3_S33": ["L3_S33_F1"], "L3_S37": ["L3_S37_F1"]}
CHECKPOINTS = (
    {"name": "first", "arrival": "next_line"},
    {"name": "entry", "arrival": None},
    {"name": "mid", "arrival": ("L3_S33", "L3_S37")},
    {"name": "late", "arrival": ("L3_S37",)},
    {"name": "end", "arrival": "end"},
)


def fake_parts():
    nan = np.nan
    dates = pd.DataFrame({
        "L0_S0_D1": [1.00, 2.00, nan, nan],    # part 4 starts in L3
        "L2_S26_D1": [5.00, nan, 25.00, nan],  # parts 1 and 3 pass L2
        "L3_S29_D1": [10.00, 20.00, 30.00, 40.00],
        "L3_S29_D2": [10.01, 20.02, nan, 40.01],     # part 3: one S29 date missing
        "L3_S33_D1": [10.02, 20.02, 30.02, 40.02],   # part 2: S33 arrives with S29_D2 (tie)
        "L3_S37_D1": [10.03, nan, 30.03, 40.03],     # part 2 never reaches S37
    })
    values = pd.DataFrame({
        "L0_S0_F1": np.array([0.1, 0.2, nan, nan], dtype="float32"),
        "L2_S26_F1": np.array([0.5, nan, 0.6, nan], dtype="float32"),
        "L3_S29_F1": np.array([1.0, 2.0, 3.0, 4.0], dtype="float32"),
        "L3_S33_F1": np.array([4.0, 5.0, 6.0, 7.0], dtype="float32"),
        "L3_S37_F1": np.array([7.0, nan, 9.0, 1.0], dtype="float32"),
    })
    start = dates.min(axis=1).to_numpy()
    end = dates.max(axis=1).to_numpy()
    return dates, values, start, end


def run(name):
    dates, values, start, end = fake_parts()
    first = station_times(dates, DATE_GROUPS)
    cut, reached = cutoffs(first, list(DATE_GROUPS), end, CHECKPOINTS)[name]
    return cut, reached, station_block(dates, values, DATE_GROUPS, NUMERIC_GROUPS, start, cut)


def l3_counts(block):
    return block["process"][:, 6::3]  # count columns of S29, S33, S37


def test_first_line_end_stops_at_the_second_line():
    cut, reached, block = run("first")
    # L0 -> L2 -> L3: cut at L2; L0 -> L3: cut at L3; L2 -> L3: cut at L3; L3 only: L3 entry.
    assert cut.tolist() == [5.00, 20.00, 30.00, 40.00]
    assert reached.tolist() == [True, True, True, False]
    assert block["process"][:, 0].tolist() == [1, 1, 0, 0]   # L0 dates kept
    assert block["process"][:, 3].tolist() == [0, 0, 1, 0]   # L2 only for the part that starts in L2
    assert np.isnan(block["numeric"][0, 1])                 # part 1 L2 measurement is in the future
    assert np.all(l3_counts(block) == 0)
    assert block["last_record"][0] == 1.00                  # alarm right after the L0 record


def test_entry_has_no_l3_information():
    cut, _, block = run("entry")
    assert np.array_equal(cut, [10.00, 20.00, 30.00, 40.00])
    assert np.all(l3_counts(block) == 0)
    assert np.isnan(block["numeric"][:, 2:]).all()
    assert block["last_record"][:3].tolist() == [5.00, 2.00, 25.00]  # L3 직전 라인 끝


def test_mid_uses_only_dates_strictly_before_arrival():
    cut, _, block = run("mid")
    assert np.array_equal(cut, [10.02, 20.02, 30.02, 40.02])
    # S29 counts: part 1 both dates, part 2 only D1 (D2 ties the cutoff), part 3 one date.
    assert block["process"][:3, 6].tolist() == [2, 1, 1]
    # S29 measurement only when every S29 date is before the cutoff.
    numeric = block["numeric"]
    assert numeric[0, 2] == 1.0 and np.isnan(numeric[1, 2]) and np.isnan(numeric[2, 2])
    # Arrival station itself is never a feature.
    assert np.isnan(numeric[:, 3]).all() and np.all(block["process"][:, 9] == 0)


def test_part_that_never_arrives_falls_back_to_its_last_record():
    cut, reached, block = run("late")
    assert reached.tolist() == [True, False, True, True]
    assert cut[1] == 20.02
    assert block["numeric"][0, 3] == 4.0 and np.isnan(block["numeric"][0, 4])
    assert block["remaining_stations"].tolist() == [1, 2, 1, 1]


def test_end_keeps_every_record():
    cut, _, block = run("end")
    assert np.isinf(cut).all()
    assert block["remaining_stations"].sum() == 0 and block["remaining_measurements"].sum() == 0
    assert block["numeric"][0].tolist() == [np.float32(0.1), 0.5, 1.0, 4.0, 7.0]
