import pandas as pd
import re
from pathlib import Path

INPUT_DIR = Path("input/xlsx-compare")


def load_files() -> dict[int, dict[str, pd.DataFrame]]:
    """Load all xlsx files, keyed by their version number."""
    files = {}
    for path in INPUT_DIR.glob("*.xlsx"):
        match = re.search(r"\((\d+)\)", path.stem)
        if match:
            num = int(match.group(1))
            files[num] = pd.read_excel(path, sheet_name=None)
    return dict(sorted(files.items()))


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize datetime columns to avoid microsecond noise."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.floor("s")
    return df.reset_index(drop=True)


def compare_sheets(
    newer: pd.DataFrame, older: pd.DataFrame, sheet: str, v_new: int, v_old: int
) -> None:
    newer = normalize(newer.copy())
    older = normalize(older.copy())

    # Rows in newer but not in older → added since older version
    merged_added = newer.merge(older, how="left", indicator=True)
    added = merged_added[merged_added["_merge"] == "left_only"].drop(columns="_merge")

    # Rows in older but not in newer → removed since older version
    merged_removed = older.merge(newer, how="left", indicator=True)
    removed = merged_removed[merged_removed["_merge"] == "left_only"].drop(
        columns="_merge"
    )

    if added.empty and removed.empty:
        return

    print(f"\n  Sheet: '{sheet}'")
    if not added.empty:
        print(f"    + {len(added)} row(s) added in v{v_new} (not in v{v_old}):")
        for _, row in added.iterrows():
            print(f"      {row.to_dict()}")
    if not removed.empty:
        print(f"    - {len(removed)} row(s) removed from v{v_new} (were in v{v_old}):")
        for _, row in removed.iterrows():
            print(f"      {row.to_dict()}")


def compare_versions(
    files: dict[int, dict[str, pd.DataFrame]], v_new: int, v_old: int
) -> None:
    new_sheets = files[v_new]
    old_sheets = files[v_old]

    all_sheets = sorted(set(new_sheets) | set(old_sheets))
    has_diff = False

    for sheet in all_sheets:
        if sheet not in old_sheets:
            print(f"\n  Sheet '{sheet}': NEW in v{v_new}")
            has_diff = True
        elif sheet not in new_sheets:
            print(f"\n  Sheet '{sheet}': REMOVED in v{v_new}")
            has_diff = True
        else:
            before = compare_sheets(
                new_sheets[sheet], old_sheets[sheet], sheet, v_new, v_old
            )
            if before is not None:
                has_diff = True

    if not has_diff:
        print("  (no differences)")


def main() -> None:
    files = load_files()
    if len(files) < 2:
        print("Need at least 2 xlsx files in input/xlsx-compare/")
        return

    versions = sorted(files.keys())
    print(f"Found versions: {versions}  (0=newest, {versions[-1]}=oldest)\n")

    for i in range(len(versions) - 1):
        v_new = versions[i]
        v_old = versions[i + 1]
        print(f"{'='*60}")
        print(f"v{v_new} (newer) vs v{v_old} (older)")
        compare_versions(files, v_new, v_old)

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()
