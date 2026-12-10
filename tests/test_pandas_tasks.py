from pathlib import Path

import pytest

from grader_contracts.pandas_tasks import TitanicInput
from pandas_tasks import analyze_titanic

TITANIC = str(Path(__file__).resolve().parent.parent / "titanic.csv")

SMALL_CSV = """PassengerId,Survived,Pclass,Age,Fare,Cabin
1,0,3,22,7.25,
2,1,1,38,71.28,C85
3,1,3,,7.92,
4,1,1,35,53.1,C123
5,0,3,35,8.05,
6,0,2,,8.46,
7,1,2,30,10.5,
"""


@pytest.fixture(scope="module")
def titanic():
    return analyze_titanic(TitanicInput(TITANIC))


@pytest.fixture
def small(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text(SMALL_CSV)
    return analyze_titanic(TitanicInput(str(path)))


def test_row_count(titanic):
    assert titanic.row_count == 891


def test_missing_by_column(titanic):
    assert titanic.missing_by_column["Age"] == 177
    assert titanic.missing_by_column["Cabin"] == 687
    assert titanic.missing_by_column["Embarked"] == 2
    assert titanic.missing_by_column["Fare"] == 0
    assert len(titanic.missing_by_column) == 12
    assert all(type(value) is int for value in titanic.missing_by_column.values())


def test_adults_over_30(titanic):
    assert titanic.adults_over_30_count == 305


def test_mean_age_by_pclass(titanic):
    assert set(titanic.mean_age_by_pclass) == {1, 2, 3}
    assert all(type(key) is int for key in titanic.mean_age_by_pclass)
    assert titanic.mean_age_by_pclass[1] == pytest.approx(38.2334, abs=1e-4)
    assert titanic.mean_age_by_pclass[2] == pytest.approx(29.8776, abs=1e-4)
    assert titanic.mean_age_by_pclass[3] == pytest.approx(25.1406, abs=1e-4)


def test_survival_rate_by_pclass(titanic):
    assert all(type(key) is int for key in titanic.survival_rate_by_pclass)
    assert titanic.survival_rate_by_pclass[1] == pytest.approx(136 / 216)
    assert titanic.survival_rate_by_pclass[2] == pytest.approx(87 / 184)
    assert titanic.survival_rate_by_pclass[3] == pytest.approx(119 / 491)


def test_highest_fares(titanic):
    assert titanic.highest_fares == [512.3292, 512.3292, 512.3292, 263.0, 263.0]
    assert all(type(fare) is float for fare in titanic.highest_fares)


def test_small_missing_values(small):
    assert small.row_count == 7
    assert small.missing_by_column == {
        "PassengerId": 0, "Survived": 0, "Pclass": 0, "Age": 2, "Fare": 0, "Cabin": 5,
    }


def test_small_age_threshold_is_strict(small):
    assert small.adults_over_30_count == 3


def test_small_missing_age_is_not_zero(small):
    assert small.mean_age_by_pclass[3] == pytest.approx((22 + 35) / 2)
    assert small.mean_age_by_pclass[2] == pytest.approx(30.0)
    assert small.mean_age_by_pclass[1] == pytest.approx((38 + 35) / 2)


def test_small_survival_rate(small):
    assert small.survival_rate_by_pclass == pytest.approx({1: 1.0, 2: 0.5, 3: 1 / 3})


def test_small_highest_fares(small):
    assert small.highest_fares == [71.28, 53.1, 10.5, 8.46, 8.05]


def test_fewer_than_five_fares(tmp_path):
    path = tmp_path / "tiny.csv"
    path.write_text("PassengerId,Survived,Pclass,Age,Fare\n1,1,1,40,100\n2,0,3,,5\n")
    summary = analyze_titanic(TitanicInput(str(path)))
    assert summary.highest_fares == [100.0, 5.0]
    assert summary.adults_over_30_count == 1
    assert summary.mean_age_by_pclass[1] == 40.0
