"""Speckle Automate function to build a PROGRAM BLOCKS area pie chart PNG."""

from pathlib import Path
import re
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


def _format_rgb_tuple(rgb: tuple[float, float, float] | None) -> str:
    """Format normalized RGB tuple for readable debug output."""
    if rgb is None:
        return "None"
    return f"({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f})"


def extract_rgb_from_applicationId(application_id: Any) -> tuple[float, float, float] | None:
    """Extract RGB tuple from renderMaterial.applicationId string.

    Supported patterns include:
    - [A=255, R=207, G=182, B=234]
    - R=207, G=182, B=234
    """
    if not isinstance(application_id, str):
        return None

    text = application_id.strip()
    if not text:
        return None

    rgba_match = re.search(
        r"A\s*=\s*(\d+)\s*,\s*R\s*=\s*(\d+)\s*,\s*G\s*=\s*(\d+)\s*,\s*B\s*=\s*(\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if rgba_match:
        red = int(rgba_match.group(2))
        green = int(rgba_match.group(3))
        blue = int(rgba_match.group(4))
        return _normalize_rgb(red, green, blue)

    # Required robust matcher that tolerates arbitrary spaces.
    rgb_match = re.search(
        r"R\s*=\s*(\d+)\s*,\s*G\s*=\s*(\d+)\s*,\s*B\s*=\s*(\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if rgb_match:
        red = int(rgb_match.group(1))
        green = int(rgb_match.group(2))
        blue = int(rgb_match.group(3))
        return _normalize_rgb(red, green, blue)

    return None


def _diffuse_int_to_rgb(diffuse_value: Any) -> tuple[float, float, float] | None:
    """Convert signed/unsigned Speckle diffuse integer to normalized RGB.

    Speckle diffuse may arrive as signed 32-bit integer (for example negative).
    Convert to unsigned and ignore alpha for visualization.
    """
    try:
        color_int = int(diffuse_value)
    except (TypeError, ValueError):
        return None

    unsigned_color = color_int & 0xFFFFFFFF
    rgb_value = unsigned_color & 0x00FFFFFF

    red = (rgb_value >> 16) & 0xFF
    green = (rgb_value >> 8) & 0xFF
    blue = rgb_value & 0xFF
    return _normalize_rgb(red, green, blue)


def _iter_scalars(obj: Any, max_depth: int = 4, _depth: int = 0):
    """Yield scalar values recursively from dict/list/object nodes."""
    if obj is None or _depth > max_depth:
        return

    if isinstance(obj, (str, int, float, bool)):
        yield obj
        return

    if isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_scalars(value, max_depth=max_depth, _depth=_depth + 1)
        return

    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _iter_scalars(value, max_depth=max_depth, _depth=_depth + 1)
        return

    if hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            yield from _iter_scalars(value, max_depth=max_depth, _depth=_depth + 1)


def _extract_color_debug(obj: Any) -> tuple[tuple[float, float, float] | None, str, Any, tuple[float, float, float] | None]:
    """Return color extraction details for debug logging.

    Returns:
        (selected_color_or_none, source, raw_source_value, parsed_from_application_id)
    """
    app_id_paths = [
        "renderMaterial.applicationId",
        "renderMaterial.ApplicationId",
        "displayValue.renderMaterial.applicationId",
        "displayStyle.renderMaterial.applicationId",
        "material.applicationId",
        "applicationId",
    ]

    for path in app_id_paths:
        application_id = _get_first_value(obj, [path])
        parsed_from_app = extract_rgb_from_applicationId(application_id)
        if parsed_from_app is not None:
            return parsed_from_app, f"applicationId:{path}", application_id, parsed_from_app

    # Secondary pass: scan renderMaterial subtree for any string containing RGB pattern.
    material_tree = _get_first_value(obj, ["renderMaterial", "displayValue.renderMaterial", "material"])
    for scalar in _iter_scalars(material_tree):
        if isinstance(scalar, str):
            parsed_from_app = extract_rgb_from_applicationId(scalar)
            if parsed_from_app is not None:
                return parsed_from_app, "applicationId:material-scan", scalar, parsed_from_app

    diffuse_paths = [
        "renderMaterial.diffuse",
        "displayValue.renderMaterial.diffuse",
        "displayStyle.renderMaterial.diffuse",
        "material.diffuse",
        "diffuse",
    ]
    for path in diffuse_paths:
        diffuse_value = _get_first_value(obj, [path])
        parsed_from_diffuse = _diffuse_int_to_rgb(diffuse_value)
        if parsed_from_diffuse is not None:
            return parsed_from_diffuse, f"diffuse:{path}", diffuse_value, None

    return None, "none", None, None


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

        category_name = _clean_category_name(_get_first_value(obj, name_paths))
        if not category_name:
            continue

        area_value = _extract_area_value(obj)
        if area_value is None:
            continue

        totals_by_name[category_name] = totals_by_name.get(category_name, 0.0) + area_value

        # Keep first valid parsed color for each category (no premature gray lock).
        if category_name not in first_color_by_name:
            selected_color, source, raw_source, parsed_from_app = _extract_color_debug(obj)
            print(
                "[COLOR_DEBUG]",
                f"type={category_name}",
                f"applicationId={_get_first_value(obj, ['renderMaterial.applicationId'])}",
                f"parsedRGB={_format_rgb_tuple(parsed_from_app)}",
                f"normalizedRGB={_format_rgb_tuple(selected_color)}",
                f"source={source}",
            )
            if selected_color is not None:
                first_color_by_name[category_name] = selected_color

    if not totals_by_name:
        raise ValueError("No valid PROGRAM BLOCKS objects with name and area were found.")

    sorted_items = sorted(totals_by_name.items(), key=lambda item: item[1], reverse=True)
    aggregated: list[tuple[str, float, tuple[float, float, float]]] = []
    for name, area_total in sorted_items:
        color = first_color_by_name.get(name)
        if color is None:
            color = DEFAULT_COLOR
            print(
                "[COLOR_DEBUG]",
                f"type={name}",
                "applicationId=None",
                "parsedRGB=None",
                f"normalizedRGB={_format_rgb_tuple(color)}",
                "source=gray_fallback",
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
    print("[PIE_DEBUG] colors=", [_format_rgb_tuple(color) for color in colors])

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
