"""Speckle Automate function to build a PROGRAM BLOCKS area pie chart PNG."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from pydantic import Field
from speckle_automate import AutomateBase, AutomationContext, execute_automate_function

PROGRAM_BLOCKS_COLLECTION_NAME = "PROGRAM BLOCKS"
OUTPUT_FILE_NAME = "program_blocks_pie_chart.png"
DEFAULT_COLOR = (0.6, 0.6, 0.6)


class FunctionInputs(AutomateBase):
    """User-defined inputs for chart output styling."""

    chart_title: str = Field(
        default="PROGRAM BLOCKS Area Distribution",
        title="Chart title",
        description="Title shown at the top of the chart.",
    )


def _get_nested_attr(obj: Any, path: str) -> Any:
    """Read nested attributes safely from Speckle objects or dictionaries."""
    current = obj
    for key in path.split("."):
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
        if current is None:
            return None
    return current


def _get_first_value(obj: Any, candidate_paths: list[str]) -> Any:
    """Get first available value from candidate nested paths."""
    for path in candidate_paths:
        value = _get_nested_attr(obj, path)
        if value is not None:
            return value
    return None


def _iter_children(obj: Any) -> list[Any]:
    """Return likely Speckle child containers for recursive traversal."""
    children: list[Any] = []
    for key in ("elements", "@elements", "children"):
        value = _get_nested_attr(obj, key)
        if isinstance(value, list):
            children.extend(value)
    return children


def _walk_recursive(root: Any):
    """Yield objects recursively from a root object tree."""
    stack = [root]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        object_id = id(current)
        if object_id in seen:
            continue
        seen.add(object_id)
        yield current
        stack.extend(_iter_children(current))


def _find_collection_by_name(root: Any, collection_name: str) -> Any | None:
    """Find a collection object with an exact name match."""
    for obj in _walk_recursive(root):
        name = _get_first_value(obj, ["name", "Name"])
        if isinstance(name, str) and name.strip() == collection_name:
            return obj
    return None


def _to_float_area(raw_value: Any) -> float | None:
    """Parse area value to float; return None for invalid values."""
    if isinstance(raw_value, dict):
        raw_value = raw_value.get("value", raw_value.get("Value", raw_value.get("displayValue")))

    if isinstance(raw_value, (int, float)):
        return float(raw_value)

    if isinstance(raw_value, str):
        cleaned = raw_value.replace(",", ".").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None

    return None


def _extract_area_value(obj: Any) -> float | None:
    """Extract area where primary source is properties.Area.

    Fallback order:
    1. properties.Area
    2. properties.area
    3. area
    """
    area_paths = [
        "properties.Area",
        "properties.area",
        "area",
        "Area",
        "parameters.Area.value",
        "parameters.area.value",
        "builtInParameters.HOST_AREA_COMPUTED.value",
    ]
    raw_area = _get_first_value(obj, area_paths)
    area_value = _to_float_area(raw_area)
    if area_value is None or area_value <= 0:
        return None
    return area_value


def _normalize_rgb(red: int, green: int, blue: int) -> tuple[float, float, float]:
    """Convert 0-255 RGB channels to matplotlib normalized RGB."""
    red_channel = max(0, min(255, red))
    green_channel = max(0, min(255, green))
    blue_channel = max(0, min(255, blue))
    return (red_channel / 255.0, green_channel / 255.0, blue_channel / 255.0)


def _format_rgb(rgb: tuple[float, float, float] | None) -> str:
    """Format normalized RGB tuple for debug output."""
    if rgb is None:
        return "None"
    return f"({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f})"


def _diffuse_int_to_rgb(diffuse_value: Any) -> tuple[float, float, float] | None:
    """Convert signed/unsigned Speckle diffuse integer to normalized RGB.

    Speckle diffuse is ARGB and may arrive as signed 32-bit integer.
    Conversion logic:
    1. Convert negative values to unsigned 32-bit integer
    2. Extract R, G, B channels with bit operations
    3. Normalize to matplotlib RGB (0.0-1.0)
    """
    try:
        color = int(diffuse_value)
    except (TypeError, ValueError):
        return None

    # convert negative signed integer to unsigned representation
    if color < 0:
        color = color + (1 << 32)

    red = (color >> 16) & 255
    green = (color >> 8) & 255
    blue = color & 255
    return _normalize_rgb(red, green, blue)


def _extract_diffuse_color_debug(
    obj: Any,
) -> tuple[
    tuple[float, float, float] | None,
    Any,
    int | None,
    tuple[int, int, int] | None,
    str,
]:
    """Extract diffuse color and return debug details.

    Returns:
        color_norm, raw_diffuse, unsigned_argb, rgb_int_channels, source_path
    """
    diffuse_paths = [
        "renderMaterial.diffuse",
        "displayValue.renderMaterial.diffuse",
        "displayStyle.renderMaterial.diffuse",
        "material.diffuse",
        "diffuse",
    ]
    for path in diffuse_paths:
        diffuse_value = _get_first_value(obj, [path])
        if diffuse_value is None:
            continue

        try:
            signed_color = int(diffuse_value)
        except (TypeError, ValueError):
            continue

        # Explicit signed ARGB -> unsigned conversion for debug visibility.
        unsigned_color = signed_color + (1 << 32) if signed_color < 0 else signed_color
        red = (unsigned_color >> 16) & 255
        green = (unsigned_color >> 8) & 255
        blue = unsigned_color & 255
        normalized = _normalize_rgb(red, green, blue)
        return normalized, diffuse_value, unsigned_color, (red, green, blue), path

    return None, None, None, None, "none"


def _clean_category_name(raw_name: Any) -> str | None:
    """Normalize category names and remove non-presentation labels."""
    if not isinstance(raw_name, str):
        return None

    label = raw_name.strip()
    if not label:
        return None

    if "|" in label:
        label = label.split("|")[-1].strip()

    if label.lower().startswith("blocks"):
        label = label[6:].strip(" -_|:")

    if label.lower() in {"generic models", "area"}:
        return None

    return label or None


def _extract_program_blocks_data(
    program_blocks_collection: Any,
) -> list[tuple[str, float, tuple[float, float, float]]]:
    """Aggregate PROGRAM BLOCKS items by name, summing area and picking first color."""
    name_paths = ["name", "Name", "parameters.Name.value", "parameters.name.value"]

    totals_by_name: dict[str, float] = {}
    first_color_by_name: dict[str, tuple[float, float, float]] = {}

    for obj in _walk_recursive(program_blocks_collection):
        if obj is program_blocks_collection:
            continue

        object_name = _get_first_value(obj, name_paths)
        category_name = _clean_category_name(object_name)
        if not category_name:
            print(
                "[COLOR_DEBUG][SKIP_NAME]",
                f"rawName={object_name}",
                "reason=missing_or_filtered_name",
            )
            continue

        area_value = _extract_area_value(obj)
        if area_value is None:
            print(
                "[COLOR_DEBUG][SKIP_AREA]",
                f"type={category_name}",
                f"areaRaw={_get_first_value(obj, ['properties.Area', 'properties.area', 'area'])}",
                "reason=missing_or_invalid_or_zero_area",
            )
            continue

        totals_by_name[category_name] = totals_by_name.get(category_name, 0.0) + area_value

        # Keep first valid diffuse-derived color for each category.
        if category_name not in first_color_by_name:
            parsed_color, raw_diffuse, unsigned_argb, rgb_int, source_path = _extract_diffuse_color_debug(obj)
            print(
                "[COLOR_DEBUG][OBJECT]",
                f"type={category_name}",
                f"objectName={object_name}",
                f"area={area_value}",
                f"rawDiffuse={raw_diffuse}",
                f"unsignedARGB={unsigned_argb}",
                f"rgbInt={rgb_int}",
                f"normalizedRGB={_format_rgb(parsed_color)}",
                f"source={source_path}",
            )
            if parsed_color is not None:
                first_color_by_name[category_name] = parsed_color
                print(
                    "[COLOR_DEBUG][GROUP_COLOR_SET]",
                    f"type={category_name}",
                    f"groupColor={_format_rgb(parsed_color)}",
                    "reason=first_valid_diffuse_color",
                )
            else:
                print(
                    "[COLOR_DEBUG][GROUP_COLOR_PENDING]",
                    f"type={category_name}",
                    "reason=no_valid_diffuse_color_on_first_seen_object",
                )
        else:
            print(
                "[COLOR_DEBUG][GROUP_COLOR_KEEP]",
                f"type={category_name}",
                f"groupColor={_format_rgb(first_color_by_name[category_name])}",
                "reason=first_valid_color_already_assigned",
            )

    if not totals_by_name:
        raise ValueError("No valid PROGRAM BLOCKS objects with name and area were found.")

    sorted_items = sorted(totals_by_name.items(), key=lambda item: item[1], reverse=True)
    aggregated: list[tuple[str, float, tuple[float, float, float]]] = []
    for name, area_total in sorted_items:
        color = first_color_by_name.get(name)
        if color is None:
            color = DEFAULT_COLOR
            print(
                "[COLOR_DEBUG][GRAY_FALLBACK]",
                f"type={name}",
                "reason=no_valid_diffuse_found_for_group",
                f"fallbackColor={_format_rgb(color)}",
            )
        else:
            print(
                "[COLOR_DEBUG][GROUP_FINAL]",
                f"type={name}",
                f"totalArea={area_total}",
                f"groupColor={_format_rgb(color)}",
            )
        aggregated.append((name, area_total, color))
    return aggregated


def _build_pie_chart(
    aggregated_data: list[tuple[str, float, tuple[float, float, float]]],
    chart_title: str,
    output_path: Path,
) -> None:
    """Create a clean presentation pie chart with legend below."""
    labels = [item[0] for item in aggregated_data]
    values = [item[1] for item in aggregated_data]
    colors = [item[2] for item in aggregated_data]

    print("[PIE_DEBUG] labels=", labels)
    print("[PIE_DEBUG] values=", values)
    print("[PIE_DEBUG] colors=", [_format_rgb(color) for color in colors])

    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, _, _ = ax.pie(
        values,
        labels=None,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.72,
        wedgeprops={"linewidth": 1.0, "edgecolor": "white"},
    )

    ax.set_title(chart_title)
    ax.axis("equal")

    legend_columns = max(1, min(4, (len(labels) + 3) // 4))
    ax.legend(
        wedges,
        labels,
        title="Type",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=legend_columns,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def automate_function(
    automate_context: AutomationContext,
    function_inputs: FunctionInputs,
) -> None:
    """Read PROGRAM BLOCKS collection and generate a pie chart PNG."""
    try:
        version_root_object = automate_context.receive_version()
        program_blocks = _find_collection_by_name(
            version_root_object, PROGRAM_BLOCKS_COLLECTION_NAME
        )
        if program_blocks is None:
            raise ValueError(
                f'Collection "{PROGRAM_BLOCKS_COLLECTION_NAME}" was not found in the model.'
            )

        aggregated_data = _extract_program_blocks_data(program_blocks)

        chart_path = Path(f"./{OUTPUT_FILE_NAME}")
        _build_pie_chart(
            aggregated_data=aggregated_data,
            chart_title=function_inputs.chart_title,
            output_path=chart_path,
        )

        automate_context.store_file_result(str(chart_path))
        automate_context.mark_run_success(
            f"Pie chart created with {len(aggregated_data)} PROGRAM BLOCKS categories."
        )
    except Exception as error:  # noqa: BLE001
        automate_context.mark_run_failed(f"Pie chart generation failed: {error}")


if __name__ == "__main__":
    execute_automate_function(automate_function, FunctionInputs)
