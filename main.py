"""Speckle Automate function for generic model type pie charts."""

import csv
from collections import Counter
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
from pydantic import Field
from speckle_automate import (
    AutomateBase,
    AutomationContext,
    execute_automate_function,
)

from flatten import flatten_base

# Common RAL color codes mapping
RAL_COLORS = {
    "1000": "#BEBD7F", "1001": "#C2B078", "1002": "#C6A664", "1003": "#E5BE01",
    "1004": "#CDA434", "1005": "#A98307", "1006": "#E4A010", "1007": "#DC9D00",
    "1011": "#8A6642", "1012": "#C7B446", "1013": "#EAE6CA", "1014": "#E1CC4F",
    "1015": "#E6D690", "1016": "#EDFF21", "1017": "#F5D033", "1018": "#F8F32B",
    "1019": "#9E9764", "1020": "#999950", "1021": "#F3DA0B", "1023": "#FAD201",
    "1024": "#AEA04B", "1027": "#9D9101", "1028": "#F4A900", "1032": "#D6AE01",
    "1033": "#F3A505", "1034": "#EFA94A", "1035": "#6A5D4D", "1036": "#705335",
    "1037": "#F39F18", "2000": "#ED760E", "2001": "#C93C20", "2002": "#CB2821",
    "2003": "#FF7514", "2004": "#F44611", "2008": "#F75E25", "2009": "#F54021",
    "2010": "#D84B20", "2011": "#EC7C26", "2012": "#E55137", "3000": "#AF2B1E",
    "3001": "#A52019", "3002": "#A2231D", "3003": "#9B111E", "3004": "#75151E",
    "3005": "#5E2129", "3007": "#412227", "3009": "#642424", "3011": "#781F19",
    "3012": "#C1876B", "3013": "#A12312", "3014": "#D36E70", "3015": "#EA899A",
    "3016": "#B32821", "3017": "#E63244", "3018": "#D53032", "3020": "#CC0605",
    "3022": "#D95030", "3027": "#C51D34", "3031": "#B32428", "4001": "#6D3F5B",
    "4002": "#922B3E", "4003": "#DE4C8A", "4004": "#641C34", "4005": "#6C4675",
    "4006": "#A03472", "4007": "#4A192C", "4008": "#924E7D", "4009": "#A18594",
    "5000": "#354D73", "5001": "#1F3438", "5002": "#20214F", "5003": "#1D1E33",
    "5004": "#18171C", "5005": "#1E2460", "5007": "#3E5F8A", "5008": "#26252D",
    "5009": "#025669", "5010": "#0E294B", "5011": "#231A24", "5012": "#3B83BD",
    "5013": "#1E213D", "5014": "#606E8C", "5015": "#2271B3", "5017": "#063971",
    "5018": "#3F888F", "5019": "#1B5583", "5020": "#1D334A", "5021": "#256D7B",
    "5022": "#252850", "5023": "#49678D", "5024": "#5D9B9B", "6000": "#316650",
    "6001": "#287233", "6002": "#2D572C", "6003": "#424632", "6004": "#1F3A3D",
    "6005": "#2F4538", "6006": "#3E3B32", "6007": "#343B29", "6008": "#39352A",
    "6009": "#31372B", "6010": "#35682D", "6011": "#587246", "6012": "#343E40",
    "6013": "#6C7156", "6014": "#47402E", "6015": "#3B3C36", "6016": "#1E5945",
    "6017": "#4C9141", "6018": "#57A639", "6019": "#BDECB6", "6020": "#2E3A23",
    "6021": "#89AC76", "6022": "#25221B", "6024": "#308446", "6025": "#3D642D",
    "6026": "#015D52", "6027": "#84C3BE", "6028": "#2C5545", "6029": "#20603D",
    "6032": "#317F43", "6033": "#497E76", "6034": "#7FB5B5", "7000": "#78858B",
    "7001": "#8A9597", "7002": "#7E7B52", "7003": "#6C7059", "7004": "#969992",
    "7005": "#646B63", "7006": "#6D6552", "7008": "#6A5F31", "7009": "#4D5645",
    "7010": "#4C514A", "7011": "#434B4D", "7012": "#4E5754", "7013": "#464531",
    "7015": "#434750", "7016": "#293133", "7021": "#23282B", "7022": "#332F2C",
    "7023": "#686C5E", "7024": "#474A51", "7026": "#2F353B", "7030": "#8B8C7A",
    "7031": "#474B4E", "7032": "#B8B799", "7033": "#7D8471", "7034": "#8F8B66",
    "7035": "#D7D7D7", "7036": "#7F7679", "7037": "#7D7F7D", "7038": "#B5B8B1",
    "7039": "#6C6960", "7040": "#9DA1AA", "7042": "#8D948D", "7043": "#4E5452",
    "7044": "#CAC4B0", "7045": "#909090", "7046": "#82898F", "7047": "#D0D0D0",
    "8000": "#826C34", "8001": "#955F20", "8002": "#6C3B2A", "8003": "#734222",
    "8004": "#8E402A", "8007": "#59351F", "8008": "#6F4F28", "8011": "#5B3A29",
    "8012": "#592321", "8014": "#382C1E", "8015": "#633A34", "8016": "#4C2F27",
    "8017": "#45322E", "8019": "#403A3A", "8022": "#212121", "8023": "#A65E2E",
    "8024": "#79553D", "8025": "#755C48", "8028": "#4E3B31", "9001": "#FDF4E3",
    "9002": "#E7EBDA", "9003": "#F4F4F4", "9004": "#282828", "9005": "#0A0A0A",
    "9006": "#A5A5A5", "9007": "#8F8F8F", "9010": "#FFFFFF", "9011": "#1C1C1C",
    "9016": "#F6F6F6", "9017": "#1E1E1E", "9018": "#D7D7D7", "9022": "#9C9C9C",
    "9023": "#828282",
}


class FunctionInputs(AutomateBase):
    """User-defined inputs for generic model pie chart generation."""

    chart_title: str = Field(
        default="Program Block Type Area Distribution",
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

        # Accept RGB strings like "255, 180, 30" or "255 180 30".
        rgb_match = re.findall(r"\d+(?:\.\d+)?", color_text)
        if len(rgb_match) >= 3:
            return _normalize_rgb_components(rgb_match[0], rgb_match[1], rgb_match[2])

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

    # Common Revit/Speckle prefix cleanup.
    if " - " in label:
        left, right = label.split(" - ", 1)
        if left.strip().lower() in {"generic models", "generic model", "program block"}:
            label = right.strip()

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


def _is_program_block_family(base) -> bool:
    """Return True when element belongs to Program Block family."""
    family_checks = [
        str(getattr(base, "family", "")),
        str(_get_first_value(base, [
            "parameters.Family.value",
            "parameters.Family Name.value",
            "type.family",
            "type.parameters.Family.value",
            "type.parameters.Family Name.value",
            "parameters.Family and Type.value",
        ]) or ""),
    ]
    return any("program block" in text.lower() for text in family_checks)


def _to_float(value: Any) -> float | None:
    """Convert number-like values to float, including unit strings."""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        cleaned = value.strip().replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
            if match:
                return float(match.group(0))

    return None


def _iter_tree_scalars(node: Any, path: str = "", visited: set[int] | None = None):
    """Yield scalar-like values from nested dict/object/list trees with paths."""
    if visited is None:
        visited = set()

    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)

    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            child_path = f"{path}.{key_str}" if path else key_str
            if isinstance(value, dict):
                extracted = value.get("value", value.get("Value", value.get("displayValue")))
                if extracted is not None and not isinstance(extracted, (dict, list, tuple, set)):
                    yield child_path, extracted
                yield from _iter_tree_scalars(value, child_path, visited)
            elif isinstance(value, (list, tuple, set)):
                for index, item in enumerate(value):
                    yield from _iter_tree_scalars(item, f"{child_path}[{index}]", visited)
            elif hasattr(value, "__dict__") and not isinstance(value, (str, bytes, int, float, bool)):
                yield from _iter_tree_scalars(value, child_path, visited)
            else:
                yield child_path, value
        return

    if isinstance(node, (list, tuple, set)):
        for index, item in enumerate(node):
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            yield from _iter_tree_scalars(item, child_path, visited)
        return

    if hasattr(node, "__dict__") and not isinstance(node, (str, bytes, int, float, bool)):
        yield from _iter_tree_scalars(vars(node), path, visited)


def _path_parameter_name(path: str) -> str:
    """Return most likely parameter name from a nested path."""
    cleaned = path.replace("[", ".").replace("]", "")
    parts = [part for part in cleaned.split(".") if part]
    if not parts:
        return ""
    if parts[-1].lower() in {"value", "displayvalue"} and len(parts) > 1:
        return parts[-2]
    return parts[-1]


def _collect_named_values(root: Any, target_names: set[str]):
    """Collect scalar parameter values whose terminal names match target names."""
    matches: list[tuple[str, str, Any]] = []
    for path, value in _iter_tree_scalars(root):
        param_name = _path_parameter_name(path)
        if param_name.lower() in target_names:
            matches.append((path, param_name, value))
    return matches


def _new_diagnostics() -> dict[str, Any]:
    """Initialize diagnostics container for extraction analysis."""
    return {
        "program_block_elements_found": 0,
        "excluded_missing_or_invalid_area": 0,
        "area_parameter_names_detected": set(),
        "area_checked_paths": set(),
        "rgb_checked_paths": set(),
    }


def _get_area(base, diagnostics: dict[str, Any] | None = None) -> float | None:
    """Extract area from preferred paths and fallback area-like parameters."""
    preferred_paths = [
        "parameters.other.AREA.value",
        "parameters.other.AREA",
        "parameters.Other.AREA.value",
        "parameters.Other.AREA",
        "parameters.OTHER.AREA.value",
        "parameters.OTHER.AREA",
        "parameters.Instance Parameters.Other.AREA.value",
        "parameters.Instance Parameters.Other.AREA",
        "parameters.instanceParameters.other.AREA.value",
        "parameters.instanceParameters.other.AREA",
    ]
    if diagnostics is not None:
        diagnostics["area_checked_paths"].update(preferred_paths)

    area = _get_first_value(base, preferred_paths)

    if isinstance(area, dict):
        area = area.get("value", area.get("Value", area.get("displayValue", area)))

    area_value = _to_float(area)
    if area_value is not None and area_value > 0:
        return area_value

    # Fallback: scan all parameters for area-like names before discarding.
    parameter_tree = _get_first_value(base, ["parameters", "Properties.Parameters"]) or getattr(base, "parameters", None)
    if parameter_tree is None:
        parameter_tree = base

    area_aliases = {"area", "gross area", "program area"}
    matched_values = _collect_named_values(parameter_tree, area_aliases)

    for path, param_name, raw_value in matched_values:
        if diagnostics is not None:
            diagnostics["area_parameter_names_detected"].add(param_name)
            diagnostics["area_checked_paths"].add(f"search:{path}")
        value = raw_value
        if isinstance(value, dict):
            value = value.get("value", value.get("Value", value.get("displayValue", value)))
        parsed = _to_float(value)
        if parsed is not None and parsed > 0:
            return parsed

    return None


def _get_type_rgb_color(base, diagnostics: dict[str, Any] | None = None) -> str | None:
    """Extract RGB color from preferred paths, then by searching type parameter tree."""
    preferred_paths = [
        "parameters.Type Parameters.Text.RGB_COLOR.value",
        "parameters.Type Parameters.Text.RGB_COLOR",
        "parameters.typeParameters.text.RGB_COLOR.value",
        "parameters.typeParameters.text.RGB_COLOR",
        "type.parameters.Text.RGB_COLOR.value",
        "type.parameters.Text.RGB_COLOR",
        "type.parameters.text.RGB_COLOR.value",
        "type.parameters.text.RGB_COLOR",
        "type.parameters.RGB_COLOR.value",
        "type.parameters.RGB_COLOR",
    ]
    if diagnostics is not None:
        diagnostics["rgb_checked_paths"].update(preferred_paths)

    rgb_value = _get_first_value(base, preferred_paths)

    if isinstance(rgb_value, dict):
        rgb_value = rgb_value.get("value", rgb_value.get("Value", rgb_value.get("displayValue", rgb_value)))

    color = _extract_color(rgb_value)
    if color:
        return color

    # Fallback: search type parameter tree for text values that look like RGB color.
    type_tree = None
    for candidate_path in ["type.parameters", "parameters.Type Parameters", "parameters.typeParameters"]:
        candidate = _get_nested_attr(base, candidate_path)
        if candidate:
            type_tree = candidate
            break

    if type_tree is None:
        return None

    for path, raw_value in _iter_tree_scalars(type_tree):
        param_name = _path_parameter_name(path).lower()
        if "rgb" in param_name and "color" in param_name:
            if diagnostics is not None:
                diagnostics["rgb_checked_paths"].add(f"search:{path}")
            parsed = _extract_color(raw_value)
            if parsed:
                return parsed

    return None


def _get_ral_code(base) -> str | None:
    """Extract RAL code from Revit object parameters or material name."""
    import re
    
    # First try direct parameter paths
    ral_paths = [
        "parameters.RAL.value",
        "parameters.RAL Code.value",
        "parameters.RAL_Code.value",
        "parameters.RALCode.value",
        "parameters.Ral.value",
        "parameters.Material RAL.value",
        "parameters.RAL Color.value",
        "parameters.Color Code.value",
        "parameters.Material.value",
        "renderMaterial.parameters.RAL.value",
        "material.parameters.RAL.value",
    ]
    ral_value = _get_first_value(base, ral_paths)
    if ral_value:
        # Clean RAL code - extract 4-digit code
        ral_str = str(ral_value).upper().strip()
        # Remove "RAL" prefix if present
        ral_str = ral_str.replace("RAL", "").replace(" ", "").replace("-", "")
        match = re.search(r'\d{4}', ral_str)
        if match:
            return match.group(0)
    
    # Try to extract RAL code from material name
    material_name = getattr(base, "material", None) or _get_first_value(base, [
        "parameters.Material.value",
        "renderMaterial.name",
        "material.name",
    ])
    
    if material_name:
        material_str = str(material_name).upper()
        # Look for RAL pattern in material name (e.g., "White RAL 9010" or "RAL9010")
        match = re.search(r'RAL\s*(\d{4})', material_str)
        if match:
            return match.group(1)
    
    # Try parameters that might contain material name
    param_names = [
        "parameters.Material Name.value",
        "parameters.MaterialName.value",
        "parameters.Material_Name.value",
        "parameters.Name.value",
    ]
    param_name = _get_first_value(base, param_names)
    if param_name:
        param_str = str(param_name).upper()
        match = re.search(r'RAL\s*(\d{4})', param_str)
        if match:
            return match.group(1)
    
    return None


def _get_ral_color(ral_code: str | None) -> str | None:
    """Get hex color from RAL code."""
    if ral_code and ral_code in RAL_COLORS:
        return RAL_COLORS[ral_code]
    return None


def _extract_generic_model_type_data(
    version_root_object,
    diagnostics: dict[str, Any] | None = None,
) -> list[tuple[str, float, float, str]]:
    """Collect Program Block area totals, percentages, and RGB colors by type."""
    if diagnostics is None:
        diagnostics = _new_diagnostics()

    all_bases = list(flatten_base(version_root_object))
    candidate_bases = [base for base in all_bases if _is_program_block_family(base)]
    diagnostics["program_block_elements_found"] = len(candidate_bases)

    type_area_totals: Counter[str] = Counter()
    type_colors: dict[str, str] = {}

    for base in candidate_bases:
        area = _get_area(base, diagnostics)
        if area is None:
            diagnostics["excluded_missing_or_invalid_area"] += 1
            continue

        raw_type_name = _get_first_value(base, [
            "parameters.Type Name.value",
            "parameters.Type.value",
            "parameters.Family and Type.value",
            "type.parameters.Type Name.value",
            "type.name",
            "name",
            "displayValue.name",
        ])
        type_name = _clean_type_label(str(raw_type_name or "Unnamed Type"))
        if _is_all_caps_type_label(type_name):
            type_name = type_name.title()

        type_area_totals[type_name] += area

        if type_name not in type_colors:
            color = _get_type_rgb_color(base, diagnostics)
            if color:
                type_colors[type_name] = color

    if not type_area_totals:
        return []

    default_palette = plt.get_cmap("tab20").colors
    ordered_types = sorted(type_area_totals.items(), key=lambda item: item[1], reverse=True)
    total_area = sum(type_area_totals.values())

    result: list[tuple[str, float, float, str]] = []
    for index, (type_name, area) in enumerate(ordered_types):
        color = type_colors.get(type_name)
        if not color:
            palette_rgb = default_palette[index % len(default_palette)]
            color = _normalize_rgb_components(*palette_rgb[:3]) or "#999999"

        percentage = (area / total_area) * 100
        result.append((type_name, area, percentage, color))

    return result


def _build_diagnostics_report(diagnostics: dict[str, Any]) -> str:
    """Build a human-readable diagnostics summary report."""
    area_names = sorted(diagnostics["area_parameter_names_detected"])
    checked_paths = sorted(diagnostics["area_checked_paths"])
    rgb_paths = sorted(diagnostics["rgb_checked_paths"])

    lines = [
        "Program Block Area Diagnostics",
        f"program_block_elements_found: {diagnostics['program_block_elements_found']}",
        f"excluded_missing_or_invalid_area: {diagnostics['excluded_missing_or_invalid_area']}",
        "detected_area_parameter_names:",
    ]
    if area_names:
        lines.extend([f"- {name}" for name in area_names])
    else:
        lines.append("- (none)")

    lines.append("checked_area_paths:")
    if checked_paths:
        lines.extend([f"- {path}" for path in checked_paths])
    else:
        lines.append("- (none)")

    lines.append("checked_rgb_paths:")
    if rgb_paths:
        lines.extend([f"- {path}" for path in rgb_paths])
    else:
        lines.append("- (none)")

    return "\n".join(lines) + "\n"


def _write_diagnostics_report(diagnostics: dict[str, Any], output_path: Path) -> None:
    """Persist diagnostics report to a text file."""
    output_path.write_text(_build_diagnostics_report(diagnostics), encoding="utf-8")


def _write_summary_csv(type_data: list[tuple[str, float, float, str]], output_path: Path) -> None:
    """Write per-type area summary for downstream review and validation."""
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["program_block_type", "total_area", "percentage_of_total_area", "rgb_color"])
        for type_name, total_area, percentage, rgb_color in type_data:
            writer.writerow([type_name, f"{total_area:.2f}", f"{percentage:.2f}", rgb_color])


def _build_pie_chart(
    type_data: list[tuple[str, float, float, str]],
    chart_title: str,
    output_path: Path,
) -> None:
    """Create and save a pie chart from Program Block area distribution."""
    selected = type_data

    # Legend entries must show only the cleaned Program Block type names.
    labels = [item[0] for item in selected]
    
    values = [item[2] for item in selected]
    colors = [item[3] for item in selected]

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
    legend_columns = min(4, max(1, len(labels)))
    ax.legend(
        wedges,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=legend_columns,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def automate_function(
    automate_context: AutomationContext,
    function_inputs: FunctionInputs,
) -> None:
    """Generate Program Block area pie chart and CSV using type RGB_COLOR values."""
    try:
        version_root_object = automate_context.receive_version()
        diagnostics = _new_diagnostics()
        type_data = _extract_generic_model_type_data(version_root_object, diagnostics)

        chart_path = Path("./revit_colors_pie_chart.png")
        summary_path = Path("./program_block_area_summary.csv")
        diagnostics_path = Path("./program_block_area_diagnostics.txt")

        if type_data:
            _build_pie_chart(
                type_data=type_data,
                chart_title=function_inputs.chart_title,
                output_path=chart_path,
            )
            automate_context.store_file_result(str(chart_path))

        _write_summary_csv(type_data, summary_path)
        _write_diagnostics_report(diagnostics, diagnostics_path)

        automate_context.store_file_result(str(summary_path))
        automate_context.store_file_result(str(diagnostics_path))

        if type_data:
            automate_context.mark_run_success(
                f"Program Block area analysis created successfully with {len(type_data)} types."
            )
        else:
            automate_context.mark_run_failed(
                "No valid area values found for Program Block elements. "
                "See program_block_area_diagnostics.txt for details."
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
