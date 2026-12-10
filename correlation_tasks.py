"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput

FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]
TARGET = "MRI_Count"


def load_brain_frame(csv_path: str) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, sep="\t", na_values=["NA"])
    frame = frame.dropna(how="all")
    frame["Gender"] = frame["Gender"].str.strip()
    return frame


def mri_correlations(frame: pd.DataFrame) -> dict[str, float]:
    correlations = frame[FEATURES].corrwith(frame[TARGET], method="pearson")
    return {feature: float(correlations[feature]) for feature in FEATURES}


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt.

    Разделите наблюдения по полу и для каждой группы вычислите корреляции
    признаков FSIQ, VIQ, PIQ, Weight, Height с MRI_Count методом Пирсона.
    В strongest_mri_feature верните название признака с наибольшим модулем
    корреляции с MRI_Count среди объединённых результатов двух групп.
    """
    frame = load_brain_frame(data.csv_path)
    men = frame[frame["Gender"] == "Male"]
    women = frame[frame["Gender"] == "Female"]
    men_correlation = mri_correlations(men)
    women_correlation = mri_correlations(women)
    candidates = [*men_correlation.items(), *women_correlation.items()]
    strongest_feature, _ = max(candidates, key=lambda item: abs(item[1]))
    return BrainCorrelationSummary(
        men_count=len(men),
        women_count=len(women),
        women_mri_correlation=women_correlation,
        men_mri_correlation=men_correlation,
        strongest_mri_feature=strongest_feature,
    )
