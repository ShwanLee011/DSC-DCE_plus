"""Export TensorBoard scalar event data to an Excel workbook.

Default log directory is the user's October 14, 2026 training run.
Run this script with the same Python environment used for TensorBoard.
"""

import os
from datetime import datetime

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_DIR = r"D:\My_Master_Project\runs\HE2.5_lol2_20261014_090700"
OUTPUT_XLSX = os.path.join(LOG_DIR, "tensorboard_scalars.xlsx")


def main():
    if not os.path.isdir(LOG_DIR):
        raise FileNotFoundError(f"TensorBoard log directory not found: {LOG_DIR}")

    print(f"Reading TensorBoard logs from: {LOG_DIR}")
    accumulator = EventAccumulator(LOG_DIR, size_guidance={"scalars": 0})
    accumulator.Reload()

    tags = accumulator.Tags().get("scalars", [])
    if not tags:
        available = accumulator.Tags()
        raise RuntimeError(
            "No scalar tags found in this event directory.\n"
            f"Available event tags: {available}\n"
            "Check that LOG_DIR points to the TensorBoard event-file directory."
        )

    records = []
    for tag in tags:
        for event in accumulator.Scalars(tag):
            records.append(
                {
                    "Step": int(event.step),
                    "WallTime": datetime.fromtimestamp(event.wall_time).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Tag": tag,
                    "Value": float(event.value),
                }
            )

    if not records:
        raise RuntimeError("Scalar tags were found, but no scalar records were read.")

    long_df = pd.DataFrame(records).sort_values(["Step", "Tag"])
    wide_df = (
        long_df.pivot_table(
            index="Step", columns="Tag", values="Value", aggfunc="last"
        )
        .reset_index()
        .sort_values("Step")
    )
    wide_df.columns.name = None

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        wide_df.to_excel(writer, sheet_name="Scalars_Wide", index=False)
        long_df.to_excel(writer, sheet_name="Scalars_Long", index=False)

    print(f"Export complete: {OUTPUT_XLSX}")
    print(f"Scalar tags exported ({len(tags)}):")
    for tag in tags:
        print(f"  - {tag}")
    print(f"Rows: {len(long_df)} scalar records; {len(wide_df)} unique steps")


if __name__ == "__main__":
    main()
