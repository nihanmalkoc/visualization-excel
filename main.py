"""Speckle Automate function for generating a zone-area pie chart from a model."""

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
    """User-defined inputs for zone pie chart generation."""

    chart_title: str = Field(
        default="Zone Area Distribution",
        title="Chart title",
        description="Title shown at the top of the chart.",
    )
    top_n_zones: int = Field(
        default=12,
        title="Top N zones",
        description="Maximum number of largest zones to show in the chart.",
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


def _to_float(value) -> float | None:
    """Convert area values to float where possible."""
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        sanitized = value.replace(",", ".").strip()
        try:
            return float(sanitized)
        except ValueError:
            return None

    return None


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


def _is_zone_like(base) -> bool:
    """Identify zone-like objects from common Speckle/Revit metadata."""
    checks = [
        str(getattr(base, "speckle_type", "")).lower(),
        str(getattr(base, "category", "")).lower(),
        str(getattr(base, "family", "")).lower(),
        str(getattr(base, "name", "")).lower(),
    ]
    return any("zone" in text or "room" in text for text in checks)


def _extract_zone_data(version_root_object) -> list[tuple[str, float, str]]:
    """Extract zone names, areas and colors from model data."""
    area_paths = [
        "area",
        "Area",
        "parameters.Area.value",
        "parameters.area.value",
        "builtInParameters.ROOM_AREA.value",
        "builtInParameters.HOST_AREA_COMPUTED.value",
    ]
    name_paths = [
        "name",
        "Name",
        "parameters.Name.value",
        "parameters.name.value",
    ]
    color_paths = [
        "renderMaterial.diffuse",
        "displayStyle.diffuse",
        "displayStyle.color",
        "material.diffuse",
        "style.color",
        "color",
    ]

    zone_areas: dict[str, float] = {}
    zone_colors: dict[str, Counter[str]] = {}

    for base in flatten_base(version_root_object):
        raw_area = _get_first_value(base, area_paths)
        area_value = _to_float(raw_area)
        if area_value is None or area_value <= 0:
            continue

        raw_name = _get_first_value(base, name_paths)
        zone_name = str(raw_name).strip() if raw_name else "Unnamed Zone"

        if not _is_zone_like(base):
            continue

        raw_color = _get_first_value(base, color_paths)
        zone_color = _to_hex_color(raw_color) if isinstance(raw_color, int) else None
        zone_color = zone_color or "#808080"

        zone_areas[zone_name] = zone_areas.get(zone_name, 0.0) + area_value
        zone_colors.setdefault(zone_name, Counter())
        zone_colors[zone_name][zone_color] += 1

    if not zone_areas:
        raise ValueError("No zone objects with positive area were found in model data.")

    ranked = sorted(zone_areas.items(), key=lambda item: item[1], reverse=True)
    result: list[tuple[str, float, str]] = []
    for name, area in ranked:
        color = zone_colors.get(name, Counter({"#808080": 1})).most_common(1)[0][0]
        result.append((name, area, color))
    return result


def _build_pie_chart(
    zone_data: list[tuple[str, float, str]],
    chart_title: str,
    top_n_zones: int,
    output_path: Path,
) -> None:
    """Create and save a pie chart from zone area data."""
    selected = zone_data[:top_n_zones]

    labels = [item[0] for item in selected]
    values = [item[1] for item in selected]
    colors = [item[2] for item in selected]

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
    """Generate a zone-area pie chart from model data and zone colors."""
    try:
        version_root_object = automate_context.receive_version()
        zone_data = _extract_zone_data(version_root_object)

        chart_path = Path("./revit_colors_pie_chart.png")
        _build_pie_chart(
            zone_data=zone_data,
            chart_title=function_inputs.chart_title,
            top_n_zones=function_inputs.top_n_zones,
            output_path=chart_path,
        )

        automate_context.store_file_result(str(chart_path))
        automate_context.mark_run_success(
            f"Zone pie chart created successfully with {len(zone_data)} zone entries."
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
