"""Speckle Automate function for generating a pie chart from Excel data."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pydantic import Field
from speckle_automate import (
    AutomateBase,
    AutomationContext,
    execute_automate_function,
)

from flatten import flatten_base


class FunctionInputs(AutomateBase):
    """User-defined inputs for the pie chart generation workflow."""

    excel_path_or_url: str = Field(
        title="Excel path or URL",
        description="Public URL or file path for the source Excel file.",
    )
    sheet_name: str | int = Field(
        default=0,
        title="Sheet name",
        description="Excel sheet name or index.",
    )
    label_column: str = Field(
        title="Label column",
        description="Column name used as pie chart labels.",
    )
    value_column: str = Field(
        title="Value column",
        description="Numeric column name used as pie chart values.",
    )
    chart_title: str = Field(
        default="Revit Colors Pie Chart",
        title="Chart title",
        description="Title shown at the top of the chart.",
    )


def _to_hex_color(raw_color: int) -> str | None:
    """Convert Speckle/Revit int color (ARGB or RGB) to hex string."""
    if raw_color is None:
        return None

    if raw_color > 0xFFFFFF:
        rgb_value = raw_color & 0xFFFFFF
    else:
        rgb_value = raw_color

    return f"#{rgb_value:06x}"


def _get_nested_attr(obj, path: str):
    """Read nested attributes safely from Speckle objects."""
    current = obj
    for key in path.split("."):
        current = getattr(current, key, None)
        if current is None:
            return None
    return current


def _extract_model_colors(version_root_object) -> list[str]:
    """Extract color values from model objects and return as ordered palette."""
    candidate_paths = [
        "displayStyle.color",
        "displayStyle.diffuse",
        "renderMaterial.diffuse",
        "style.color",
        "color",
    ]

    color_counter: Counter[str] = Counter()

    for base in flatten_base(version_root_object):
        for path in candidate_paths:
            raw_value = _get_nested_attr(base, path)
            if isinstance(raw_value, int):
                color_hex = _to_hex_color(raw_value)
                if color_hex:
                    color_counter[color_hex] += 1

    return [color for color, _count in color_counter.most_common()]


def _build_pie_chart(
    dataframe: pd.DataFrame,
    labels_column: str,
    values_column: str,
    chart_title: str,
    colors: list[str],
    output_path: Path,
) -> None:
    """Create and save a pie chart from a dataframe."""
    if labels_column not in dataframe.columns:
        raise ValueError(f"Label column not found: {labels_column}")
    if values_column not in dataframe.columns:
        raise ValueError(f"Value column not found: {values_column}")

    labels = dataframe[labels_column].astype(str).tolist()
    values = pd.to_numeric(dataframe[values_column], errors="coerce").fillna(0).tolist()

    if not any(v > 0 for v in values):
        raise ValueError("Value column does not contain positive numeric values.")

    if not colors:
        colors = [f"C{i % 10}" for i in range(len(values))]

    color_cycle = [colors[i % len(colors)] for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.pie(
        values,
        labels=labels,
        colors=color_cycle,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.axis("equal")
    ax.set_title(chart_title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def automate_function(
    automate_context: AutomationContext,
    function_inputs: FunctionInputs,
) -> None:
    """Generate a pie chart from Excel data using model colors as palette."""
    try:
        version_root_object = automate_context.receive_version()
        model_colors = _extract_model_colors(version_root_object)

        data_frame = pd.read_excel(
            function_inputs.excel_path_or_url,
            sheet_name=function_inputs.sheet_name,
        )

        chart_path = Path("./revit_colors_pie_chart.png")
        _build_pie_chart(
            dataframe=data_frame,
            labels_column=function_inputs.label_column,
            values_column=function_inputs.value_column,
            chart_title=function_inputs.chart_title,
            colors=model_colors,
            output_path=chart_path,
        )

        automate_context.store_file_result(str(chart_path))
        automate_context.mark_run_success(
            f"Pie chart created successfully with {len(model_colors)} model colors."
        )
    except Exception as error:  # noqa: BLE001
        automate_context.mark_run_failed(f"Pie chart generation failed: {error}")


def automate_function_without_inputs(automate_context: AutomationContext) -> None:
    """A function example without inputs.

    If your function does not need any input variables,
     besides what the automation context provides,
     the inputs argument can be omitted.
    """
    pass


# make sure to call the function with the executor
if __name__ == "__main__":
    # NOTE: always pass in the automate function by its reference; do not invoke it!

    # Pass in the function reference with the inputs schema to the executor.
    execute_automate_function(automate_function, FunctionInputs)

    # If the function has no arguments, the executor can handle it like so
    # execute_automate_function(automate_function_without_inputs)
