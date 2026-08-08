import pandas as pd


FEATURES = [
    "GRE_Score",
    "TOEFL_Score",
    "University_Rating",
    "SOP",
    "LOR",
    "CGPA",
    "Research",
]

NUMERIC = [
    "GRE_Score",
    "TOEFL_Score",
    "SOP",
    "LOR",
    "CGPA",
]

CATEGORICAL = [
    "University_Rating",
    "Research",
]

TARGET = "Admit_Chance"


def validate_data(
    frame: pd.DataFrame,
    require_target: bool = True
) -> pd.DataFrame:

    required = FEATURES + (
        [TARGET] if require_target else []
    )

    missing = sorted(
        set(required) - set(frame.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: "
            f"{', '.join(missing)}"
        )


    result = frame[required].copy()


    result[FEATURES] = result[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )


    if result[FEATURES].isna().any().any():
        raise ValueError(
            "Feature values must be numeric and non-empty."
        )


    if (result["GRE_Score"] < 260).any() or (
        result["GRE_Score"] > 340
    ).any():
        raise ValueError(
            "GRE score must be between 260 and 340."
        )


    if (result["TOEFL_Score"] < 0).any():
        raise ValueError(
            "TOEFL score cannot be negative."
        )


    if (
        (result["University_Rating"] < 1) |
        (result["University_Rating"] > 5)
    ).any():
        raise ValueError(
            "University rating must be between 1 and 5."
        )


    if (
        (result["CGPA"] < 0) |
        (result["CGPA"] > 10)
    ).any():
        raise ValueError(
            "CGPA must be between 0 and 10."
        )


    if not result["Research"].isin([0, 1]).all():
        raise ValueError(
            "Research must contain only 0 or 1."
        )


    if require_target:

        target = pd.to_numeric(
            result[TARGET],
            errors="coerce"
        )

        if target.isna().any():
            raise ValueError(
                "Admit_Chance must contain numeric values."
            )


        if target.max() <= 1:

            result[TARGET] = (
                target >= 0.80
            ).astype(int)

        else:

            result[TARGET] = target.astype(int)


        if result[TARGET].nunique() < 2:
            raise ValueError(
                "Admit_Chance must produce both classes "
                "at the 0.80 threshold."
            )


    return result