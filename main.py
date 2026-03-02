"""Speckle Automate function for generic model type pie charts."""

from collections import Counter
from pathlib import Path
from typing import Any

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


def _to_hex_color(raw_color: int) -> str | None:
    """Convert Speckle/Revit int color (ARGB or RGB) to hex string."""
    if raw_color is None:
        return None

    if raw_color > 0xFFFFFF:
        rgb_value = raw_color & 0xFFFFFF
    else:
        rgb_value = raw_color

    return f"#{rgb_value:06x}"


def _normalize_rgb_components(red: Any, green: Any, blue: Any) -> str | None:
    """Normalize RGB values (0-1 or 0-255) and return hex color."""
    try:
        red_value = float(red)
        green_value = float(green)
        blue_value = float(blue)
    except (TypeError, ValueError):
        return None

    if max(red_value, green_value, blue_value) <= 1.0:
        red_value *= 255
        green_value *= 255
        blue_value *= 255

    red_channel = max(0, min(255, int(round(red_value))))
    green_channel = max(0, min(255, int(round(green_value))))
    blue_channel = max(0, min(255, int(round(blue_value))))
    return f"#{red_channel:02x}{green_channel:02x}{blue_channel:02x}"


def _extract_color(raw_color: Any) -> str | None:
    """Extract hex color from int, string, tuple, dict, or object RGB formats."""
    if raw_color is None:
        return None

    if isinstance(raw_color, int):
        return _to_hex_color(raw_color)

    if isinstance(raw_color, str):
        color_text = raw_color.strip()
        if color_text.startswith("#") and len(color_text) in (7, 9):
            return color_text[:7].lower()

    if isinstance(raw_color, (tuple, list)) and len(raw_color) >= 3:
        return _normalize_rgb_components(raw_color[0], raw_color[1], raw_color[2])

    if isinstance(raw_color, dict):
        red = raw_color.get("r", raw_color.get("R", raw_color.get("red", raw_color.get("Red"))))
        green = raw_color.get("g", raw_color.get("G", raw_color.get("green", raw_color.get("Green"))))
        blue = raw_color.get("b", raw_color.get("B", raw_color.get("blue", raw_color.get("Blue"))))
        if red is not None and green is not None and blue is not None:
            return _normalize_rgb_components(red, green, blue)

    red_attr = getattr(raw_color, "r", getattr(raw_color, "R", getattr(raw_color, "red", None)))
    green_attr = getattr(raw_color, "g", getattr(raw_color, "G", getattr(raw_color, "green", None)))
    blue_attr = getattr(raw_color, "b", getattr(raw_color, "B", getattr(raw_color, "blue", None)))
    if red_attr is not None and green_attr is not None and blue_attr is not None:
        return _normalize_rgb_components(red_attr, green_attr, blue_attr)

    return None


def _clean_type_label(raw_label: str) -> str:
    """Clean type labels for chart and legend display."""
    if not raw_label:
        return "Unnamed Type"

    label = raw_label.strip()
    if "|" in label:
        label = label.split("|")[-1].strip()

    lower_label = label.lower()
    if lower_label.startswith("blocks"):
        label = label[6:].strip(" -_|:")

    return label or "Unnamed Type"


def _is_all_caps_type_label(label: str) -> bool:
    """Return True when label is all-uppercase (ignoring digits/symbols)."""
    stripped = label.strip()
    if not stripped:
        return False

    letters = [char for char in stripped if char.isalpha()]
    if not letters:
        return False

    return stripped == stripped.upper()


def _get_nested_attr(obj, path: str):
    """Read nested attributes safely from Speckle objects."""
    current = obj
    for key in path.split("."):
        if isinstance(current, dict):
            current = current.get(key)
        else:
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
        "renderMaterial.color",
        "displayStyle.diffuse",
        "displayStyle.color",
        "material.diffuse",
        "material.color",
        "style.color",
        "color",
    ]

    type_counts: dict[str, float] = {}
    type_colors: dict[str, Counter[str]] = {}

    for base in flatten_base(version_root_object):
        if not _is_generic_model(base):
            continue

        raw_type = _get_first_value(base, type_paths)
        type_name = _clean_type_label(str(raw_type).strip() if raw_type else "Unnamed Type")
        if type_name == "Unnamed Type":
            raw_family = _get_first_value(base, family_paths)
            type_name = _clean_type_label(str(raw_family).strip() if raw_family else "Generic Model")

        if not _is_all_caps_type_label(type_name):
            continue

        raw_color = _get_first_value(base, color_paths)
        type_color = _extract_color(raw_color)
        type_color = type_color or "#808080"

        type_counts[type_name] = type_counts.get(type_name, 0.0) + 1.0
        type_colors.setdefault(type_name, Counter())
        type_colors[type_name][type_color] += 1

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
    output_path: Path,
) -> None:
    """Create and save a pie chart from generic model type data."""
    selected = type_data

    labels = [item[0] for item in selected]
    values = [item[1] for item in selected]
    colors = [item[2] for item in selected]

    fig, ax = plt.subplots(figsize=(12, 8))
    wedges, _, _ = ax.pie(
        values,
        labels=None,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.72,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
    )
    ax.axis("equal")
    ax.set_title(chart_title)
    ax.legend(
        wedges,
        labels,
        title="Type",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
    )
    fig.subplots_adjust(right=0.75)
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
