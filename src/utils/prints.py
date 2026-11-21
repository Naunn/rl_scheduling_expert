import pandas as pd


def _format_table_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return f"{value:,.0f}"
        return f"{value:,.2f}"
    return str(value)


def print_pretty_table(title: str, df: pd.DataFrame, columns: list[str] | None = None) -> None:
    frame = df.copy()
    if columns is not None:
        frame = frame.loc[:, [col for col in columns if col in frame.columns]]

    if frame.empty:
        print(f"\n=== {title} ===")
        print("(no rows)")
        return

    frame = frame.reset_index(drop=True)
    frame.insert(0, "#", frame.index + 1)
    formatted = frame.map(_format_table_value)

    widths = {col: max(len(str(col)), formatted[col].map(len).max()) for col in formatted.columns}

    def render_row(values: pd.Series) -> str:
        return "| " + " | ".join(f"{values[col]!s:<{widths[col]}}" for col in formatted.columns) + " |"

    border = "+-" + "-+-".join("-" * widths[col] for col in formatted.columns) + "-+"
    header = "| " + " | ".join(f"{col!s:<{widths[col]}}" for col in formatted.columns) + " |"

    print(f"\n{title}")
    print(border)
    print(header)
    print(border)
    for _, row in formatted.iterrows():
        print(render_row(row))
    print(border)


def print_fleet_table(fleet: dict) -> None:
    fleet_rows = [
        {
            "plane": plane_id,
            "initial_airport": data["initial_airport"],
            "seats": data["seats"],
            "speed": data["speed"],
            "fixed_cost": data["fixed_cost"],
            "hourly_cost": data["hourly_cost"],
        }
        for plane_id, data in fleet.items()
    ]
    fleet_df = pd.DataFrame(fleet_rows).sort_values(["initial_airport", "plane"]).reset_index(drop=True)
    print_pretty_table(
        "FLEET / PLANES",
        fleet_df,
        columns=[
            "plane",
            "initial_airport",
            "seats",
            "speed",
            "fixed_cost",
            "hourly_cost",
        ],
    )


def print_schedule_table(flights: list[dict], title: str = "PRESCHEDULE") -> None:
    schedule_df = pd.DataFrame(flights)
    if schedule_df.empty:
        print_pretty_table(title, schedule_df)
        return

    columns = ["id", "origin", "dest", "start", "pass", "total_ticket_price"]
    available_columns = [col for col in columns if col in schedule_df.columns]
    schedule_df = schedule_df.loc[:, available_columns].sort_values(["start", "id"]).reset_index(drop=True)
    print_pretty_table(title, schedule_df, columns=available_columns)
