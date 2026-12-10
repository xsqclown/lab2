from pathlib import Path

import numpy as np
import pytest

from correlation_tasks import FEATURES, analyze_brain_correlations, load_brain_frame
from grader_contracts.correlation_tasks import BrainDataInput

BRAIN = str(Path(__file__).resolve().parent.parent / "brainsize.txt")

HEADER = "Gender\tFSIQ\tVIQ\tPIQ\tWeight\tHeight\tMRI_Count\n"


@pytest.fixture(scope="module")
def summary():
    return analyze_brain_correlations(BrainDataInput(BRAIN))


def write_brain(tmp_path, rows):
    path = tmp_path / "brain.txt"
    path.write_text(HEADER + "".join("\t".join(map(str, row)) + "\n" for row in rows))
    return str(path)


def test_group_sizes(summary):
    assert summary.men_count == 20
    assert summary.women_count == 20


def test_na_values_are_missing():
    frame = load_brain_frame(BRAIN)
    assert len(frame) == 40
    assert frame["Weight"].isna().sum() == 2
    assert frame["Height"].isna().sum() == 1
    assert frame["Weight"].dtype.kind == "f"


def test_correlation_keys(summary):
    assert list(summary.women_mri_correlation) == FEATURES
    assert list(summary.men_mri_correlation) == FEATURES
    assert "MRI_Count" not in summary.men_mri_correlation


def test_women_correlations(summary):
    assert summary.women_mri_correlation["FSIQ"] == pytest.approx(0.325697, abs=1e-6)
    assert summary.women_mri_correlation["VIQ"] == pytest.approx(0.254933, abs=1e-6)
    assert summary.women_mri_correlation["PIQ"] == pytest.approx(0.396157, abs=1e-6)
    assert summary.women_mri_correlation["Weight"] == pytest.approx(0.446271, abs=1e-6)
    assert summary.women_mri_correlation["Height"] == pytest.approx(0.174541, abs=1e-6)


def test_men_correlations(summary):
    assert summary.men_mri_correlation["FSIQ"] == pytest.approx(0.498369, abs=1e-6)
    assert summary.men_mri_correlation["VIQ"] == pytest.approx(0.413105, abs=1e-6)
    assert summary.men_mri_correlation["PIQ"] == pytest.approx(0.568237, abs=1e-6)
    assert summary.men_mri_correlation["Weight"] == pytest.approx(-0.076875, abs=1e-6)
    assert summary.men_mri_correlation["Height"] == pytest.approx(0.301543, abs=1e-6)


def test_correlations_match_numpy(summary):
    frame = load_brain_frame(BRAIN)
    women = frame[frame["Gender"] == "Female"]
    expected = np.corrcoef(women["FSIQ"], women["MRI_Count"])[0, 1]
    assert summary.women_mri_correlation["FSIQ"] == pytest.approx(expected)


def test_strongest_feature(summary):
    assert summary.strongest_mri_feature == "PIQ"


def test_strongest_feature_uses_absolute_value(tmp_path):
    rows = [
        ("Male", 100, 100, 100, 200, 60, 1000),
        ("Male", 115, 105, 95, 150, 70, 1100),
        ("Male", 120, 95, 105, 100, 65, 1200),
        ("Female", 100, 100, 100, 120, 60, 900),
        ("Female", 105, 110, 90, 130, 62, 950),
        ("Female", 95, 90, 110, 110, 61, 1000),
    ]
    summary = analyze_brain_correlations(BrainDataInput(write_brain(tmp_path, rows)))
    assert summary.men_mri_correlation["Weight"] == pytest.approx(-1.0)
    assert summary.men_mri_correlation["FSIQ"] < 0.99
    assert summary.strongest_mri_feature == "Weight"


def test_strongest_feature_from_women_group(tmp_path):
    rows = [
        ("Male", 100, 110, 90, 150, 70, 1000),
        ("Male", 120, 90, 110, 160, 72, 1050),
        ("Male", 110, 100, 100, 140, 68, 1100),
        ("Female", 100, 100, 100, 120, 60, 900),
        ("Female", 100, 100, 100, 130, 62, 950),
        ("Female", 101, 99, 100, 140, 61, 1000),
    ]
    summary = analyze_brain_correlations(BrainDataInput(write_brain(tmp_path, rows)))
    assert summary.women_mri_correlation["Weight"] == pytest.approx(1.0)
    assert summary.strongest_mri_feature == "Weight"


def test_na_rows_are_skipped_pairwise(tmp_path):
    rows = [
        ("Male", 100, 100, 100, "NA", 60, 1000),
        ("Male", 110, 105, 95, 150, "NA", 1100),
        ("Male", 120, 95, 105, 160, 65, 1200),
        ("Male", 130, 96, 104, 170, 66, 1300),
        ("Female", 100, 100, 100, 120, 60, 900),
        ("Female", 105, 110, 90, 130, 61, 950),
        ("Female", 95, 90, 110, 110, 62, 1000),
    ]
    summary = analyze_brain_correlations(BrainDataInput(write_brain(tmp_path, rows)))
    assert summary.men_count == 4
    assert summary.women_count == 3
    assert summary.men_mri_correlation["FSIQ"] == pytest.approx(1.0)
    assert summary.men_mri_correlation["Weight"] == pytest.approx(1.0)
