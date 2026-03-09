"""Unit tests for Program Block area and RGB_COLOR extraction logic."""

from main import (
    _build_diagnostics_report,
    _clean_type_label,
    _extract_generic_model_type_data,
    _new_diagnostics,
)


class MockBase:
    """Simple Speckle-like object for unit tests."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_extract_program_block_area_and_rgb_color():
    """Aggregate Program Block areas by type and use RGB_COLOR for colors."""
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type A"},
                    "other": {
                        "AREA": {"value": 10},
                    },
                },
                type=MockBase(
                    parameters={
                        "Text": {
                            "RGB_COLOR": {"value": "255, 0, 0"},
                        }
                    }
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type A"},
                    "other": {
                        "AREA": {"value": "5.5 m2"},
                    },
                },
                type=MockBase(
                    parameters={}
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type B"},
                    "other": {
                        "AREA": {"value": 20},
                    },
                },
                type=MockBase(
                    parameters={
                        "Text": {
                            "RGB_COLOR": {"value": "#00ff00"},
                        }
                    }
                ),
            ),
            MockBase(
                family="Other Family",
                parameters={
                    "Type Name": {"value": "Ignored"},
                    "other": {
                        "AREA": {"value": 999},
                    },
                },
                type=MockBase(
                    parameters={
                        "Text": {
                            "RGB_COLOR": {"value": "0,0,255"},
                        }
                    }
                ),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root)

    # Sorted by descending area, so Type B should come first.
    assert data[0][0] == "Type B"
    assert data[0][1] == 20
    assert abs(data[0][2] - 56.33802816901409) < 1e-9
    assert data[0][3] == "#00ff00"

    assert data[1][0] == "Type A"
    assert data[1][1] == 15.5
    assert abs(data[1][2] - 43.66197183098591) < 1e-9
    assert data[1][3] == "#ff0000"

    total_share = data[0][2] + data[1][2]
    assert abs(total_share - 100) < 0.001


def test_extract_area_from_instance_other_area_parameter():
    """Read AREA from instance parameters.other group, including scalar payloads."""
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type C"},
                    "other": {
                        "AREA": {"value": "12.0"},
                    },
                },
                type=MockBase(
                    parameters={
                        "Text": {
                            "RGB_COLOR": {"value": "0, 0, 255"},
                        }
                    }
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type D"},
                    "other": {
                        "AREA": "8.0",
                    },
                },
                type=MockBase(
                    parameters={
                        "Text": {
                            "RGB_COLOR": {"value": "255, 255, 0"},
                        }
                    }
                ),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root)
    labels = {item[0]: item for item in data}

    assert labels["Type C"][2] == 60.0
    assert labels["Type D"][2] == 40.0


def test_extract_from_instance_parameters_other_group():
    """Read AREA from Instance Parameters > Other while type/family come from normal fields."""
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "HOTELS"},
                    "Instance Parameters": {
                        "Other": {
                            "AREA": {"value": "100"},
                        }
                    }
                },
                type=MockBase(parameters={"Text": {"RGB_COLOR": {"value": "255, 0, 0"}}}),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "HOTELS"},
                    "Instance Parameters": {
                        "Other": {
                            "AREA": "50",
                        }
                    }
                },
                type=MockBase(parameters={"Text": {"RGB_COLOR": {"value": "255, 0, 0"}}}),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "ENTERTAINMENT"},
                    "Instance Parameters": {
                        "Other": {
                            "AREA": "150",
                        }
                    }
                },
                type=MockBase(parameters={"Text": {"RGB_COLOR": {"value": "0, 255, 0"}}}),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root)
    labels = {item[0]: item for item in data}

    assert labels["Hotels"][1] == 150.0
    assert labels["Hotels"][2] == 50.0
    assert labels["Hotels"][3] == "#ff0000"
    assert labels["Entertainment"][1] == 150.0
    assert labels["Entertainment"][2] == 50.0
    assert labels["Entertainment"][3] == "#00ff00"


def test_fallback_area_and_rgb_search_with_diagnostics():
    """Fallback search should pick Gross Area and rgb_color-like fields from type tree."""
    diagnostics = _new_diagnostics()
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "OFFICE"},
                    "Instance Parameters": {
                        "Other": {
                            "Gross Area": "120.5",
                        }
                    },
                    "Type Parameters": {
                        "Text": {
                            "My RGB Color": "227,117,232",
                        }
                    },
                },
                type=MockBase(parameters={}),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "OFFICE"},
                    "Instance Parameters": {
                        "Other": {
                            "Program Area": "79.5",
                        }
                    },
                },
                type=MockBase(parameters={}),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "INVALID"},
                    "Instance Parameters": {
                        "Other": {
                            "AREA": "not-a-number",
                        }
                    },
                },
                type=MockBase(parameters={}),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root, diagnostics)
    assert len(data) == 1
    assert data[0][0] == "Office"
    assert data[0][1] == 200.0
    assert data[0][2] == 100.0
    assert data[0][3] == "#e375e8"

    assert diagnostics["program_block_elements_found"] == 3
    assert diagnostics["excluded_missing_or_invalid_area"] == 1
    assert "Gross Area" in diagnostics["area_parameter_names_detected"]
    assert "Program Area" in diagnostics["area_parameter_names_detected"]

    report = _build_diagnostics_report(diagnostics)
    assert "program_block_elements_found: 3" in report
    assert "excluded_missing_or_invalid_area: 1" in report


def test_clean_type_label_removes_generic_models_prefix():
    """Legend labels should contain only the type name."""
    assert _clean_type_label("Generic Models - SKY ZONE") == "SKY ZONE"
    assert _clean_type_label("Program Block - HOTELS") == "HOTELS"
