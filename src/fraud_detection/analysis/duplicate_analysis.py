# Investigate duplicate transaction records and label conflicts:

import pandas as pd

from fraud_detection.data.ingestion import load_transactions


def analyze_duplicates(df: pd.DataFrame) -> None:
    duplicate_mask = df.duplicated(keep=False)
    excess_mask = df.duplicated(keep="first")

    duplicate_rows = df.loc[duplicate_mask]
    excess_rows = df.loc[excess_mask]

    # Check whether identical input features have different target labels.
    feature_columns = [column for column in df.columns if column != "Class"]

    label_counts = (
        df.groupby(feature_columns, dropna=False)["Class"]
        .nunique()
    )
    conflicting_groups = label_counts[label_counts > 1]

    print("\nDUPLICATE INVESTIGATION")

    print(f"Total dataset rows: {len(df):,}")
    print(f"Rows involved in duplicate groups: {len(duplicate_rows):,}")
    print(f"Excess rows if exact duplicates are removed: {len(excess_rows):,}")

    print("\nClass distribution of excess duplicate rows:")
    print(excess_rows["Class"].value_counts().sort_index())

    print("\nClass distribution of rows retained:")
    retained_rows = df.loc[~excess_mask]
    print(retained_rows["Class"].value_counts().sort_index())

    print("\nIdentical feature groups with conflicting labels:")
    print(f"Number of conflicting groups: {len(conflicting_groups):,}")

    if not conflicting_groups.empty:
        print("\nExamples of conflicting feature groups:")
        print(
            df[df.duplicated(subset=feature_columns, keep=False)]
            .sort_values(feature_columns)
            .head(10)
            .to_string(index=False)
        )

    print("\nInvestigation complete.")


if __name__ == "__main__":
    transactions = load_transactions()
    analyze_duplicates(transactions)