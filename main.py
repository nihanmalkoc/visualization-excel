"""Speckle Automate function for generic model type pie charts."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from pydantic import Field
from speckle_automate import (
    AutomateBase,
    AutomationContext,
    execute_automate_function,
)

from flatten import flatten_base


class FunctionInputs(AutomateBase):
    """User-defined inputs for generic model pie chart generation."""

    chart_title: str = Field(
        default="Generic Model Type Distribution",
        title="Chart title",
        description="Title shown at the top of the chart.",
    )
    top_n_types: int = Field(
        default=12,
        title="Top N types",
        description="Maximum number of largest generic model types to show.",
        ge=1,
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


def _get_first_value(obj, candidate_paths: list[str]):
    """Get the first non-null value from candidate nested paths."""
    for path in candidate_paths:
        value = _get_nested_attr(obj, path)
        if value is not None:
            return value
    return None


def _is_generic_model(base) -> bool:
    """Identify generic model objects from common Speckle/Revit metadata."""
    checks = [
        str(getattr(base, "speckle_type", "")).lower(),
        str(getattr(base, "category", "")).lower(),
        str(_get_first_value(base, ["parameters.Category.value", "parameters.category.value"]) or "").lower(),
        str(getattr(base, "family", "")).lower(),
        str(getattr(base, "name", "")).lower(),
    ]
    return any("generic" in text and "model" in text for text in checks)


def _extract_generic_model_type_data(version_root_object) -> list[tuple[str, float, str]]:
    """Extract generic model type counts and representative colors from model data."""
    type_paths = [
        "type",
        "typeName",
        "parameters.Type Name.value",
        "parameters.Type.value",
        "parameters.name.value",
        "name",
        "Name",
    ]
    family_paths = [
        "family",
        "familyName",
        "parameters.Family.value",
        "parameters.family.value",
    ]
    color_paths = [
        "renderMaterial.diffuse",
        "displayStyle.diffuse",
        "displayStyle.color",
        "material.diffuse",
        "style.color",
        "color",
    ]

    type_counts: dict[str, float] = {}
    type_colors: dict[str, Counter[str]] = {}

    for base in flatten_base(version_root_object):
        if not _is_generic_model(base):
            continue

        raw_type = _get_first_value(base, type_paths)
        raw_family = _get_first_value(base, family_paths)
        type_name = str(raw_type).strip() if raw_type else "Unnamed Type"
        family_name = str(raw_family).strip() if raw_family else "Generic Model"
        label = f"{family_name} | {type_name}"

        raw_color = _get_first_value(base, color_paths)
        type_color = _to_hex_color(raw_color) if isinstance(raw_color, int) else None
        type_color = type_color or "#808080"

        type_counts[label] = type_counts.get(label, 0.0) + 1.0
        type_colors.setdefault(label, Counter())
        type_colors[label][type_color] += 1

    if not type_counts:
        raise ValueError("No generic model objects were found in model data.")

    ranked = sorted(type_counts.items(), key=lambda item: item[1], reverse=True)
    result: list[tuple[str, float, str]] = []
    for name, count in ranked:
        color = type_colors.get(name, Counter({"#808080": 1})).most_common(1)[0][0]
        result.append((name, count, color))
    return result


def _build_pie_chart(
    type_data: list[tuple[str, float, str]],
    chart_title: str,
    top_n_types: int,
    output_path: Path,
) -> None:
    """Create and save a pie chart from generic model type data."""
    selected = type_data[:top_n_types]

    labels = [item[0] for item in selected]
    values = [item[1] for item in selected]
    colors = [item[2] for item in selected]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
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
    """Generate a generic-model-type pie chart from model data and type colors."""
    try:
        version_root_object = automate_context.receive_version()
        type_data = _extract_generic_model_type_data(version_root_object)

        chart_path = Path("./revit_colors_pie_chart.png")
        _build_pie_chart(
            type_data=type_data,
            chart_title=function_inputs.chart_title,
            top_n_types=function_inputs.top_n_types,
            output_path=chart_path,
        )

        automate_context.store_file_result(str(chart_path))
        automate_context.mark_run_success(
            f"Type pie chart created successfully with {len(type_data)} generic model entries."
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
