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


def _get_ral_code(base) -> str | None:
    """Extract RAL code from Revit object parameters."""
    ral_paths = [
        "parameters.RAL.value",
        "parameters.RAL Code.value",
        "parameters.RAL_Code.value",
        "parameters.RALCode.value",
        "parameters.Ral.value",
        "parameters.Material RAL.value",
        "parameters.RAL Color.value",
        "parameters.Color Code.value",
        "renderMaterial.parameters.RAL.value",
        "material.parameters.RAL.value",
    ]
    ral_value = _get_first_value(base, ral_paths)
    if ral_value:
        # Clean RAL code - extract 4-digit code
        ral_str = str(ral_value).upper().strip()
        # Remove "RAL" prefix if present
        ral_str = ral_str.replace("RAL", "").replace(" ", "").replace("-", "")
        # Extract 4-digit code
        import re
        match = re.search(r'\d{4}', ral_str)
        if match:
            return match.group(0)
    return None


def _get_ral_color(ral_code: str | None) -> str | None:
    """Get hex color from RAL code."""
    if ral_code and ral_code in RAL_COLORS:
        return RAL_COLORS[ral_code]
    return None


def _extract_generic_model_type_data(version_root_object) -> list[tuple[str, float, str, str | None]]:
    """Extract generic model type counts, colors, and RAL codes from model data."""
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
    type_ral_codes: dict[str, Counter[str]] = {}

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

        # Extract RAL code
        ral_code = _get_ral_code(base)
        
        # Get color from RAL code first, fallback to material color
        type_color = None
        if ral_code:
            type_color = _get_ral_color(ral_code)
        
        if not type_color:
            raw_color = _get_first_value(base, color_paths)
            type_color = _extract_color(raw_color)
        
        type_color = type_color or "#808080"

        type_counts[type_name] = type_counts.get(type_name, 0.0) + 1.0
        type_colors.setdefault(type_name, Counter())
        type_colors[type_name][type_color] += 1
        
        if ral_code:
            type_ral_codes.setdefault(type_name, Counter())
            type_ral_codes[type_name][ral_code] += 1

    if not type_counts:
        raise ValueError("No generic model objects were found in model data.")

    ranked = sorted(type_counts.items(), key=lambda item: item[1], reverse=True)
    result: list[tuple[str, float, str, str | None]] = []
    for name, count in ranked:
        color = type_colors.get(name, Counter({"#808080": 1})).most_common(1)[0][0]
        ral_code = type_ral_codes.get(name, Counter()).most_common(1)
        ral = ral_code[0][0] if ral_code else None
        result.append((name, count, color, ral))
    return result


def _build_pie_chart(
    type_data: list[tuple[str, float, str, str | None]],
    chart_title: str,
    output_path: Path,
) -> None:
    """Create and save a pie chart from generic model type data with RAL codes."""
    selected = type_data

    # Add RAL codes to labels if available
    labels = []
    for item in selected:
        label = item[0]
        ral_code = item[3] if len(item) > 3 else None
        if ral_code:
            label = f"{label} (RAL {ral_code})"
        labels.append(label)
    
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
