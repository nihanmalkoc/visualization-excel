"""Unit tests for Program Block area and RGB-CODE extraction logic."""

from main import _extract_generic_model_type_data


class MockBase:
    """Simple Speckle-like object for unit tests."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_extract_program_block_area_and_rgb_code():
    """Aggregate Program Block areas by type and use RGB-CODE for colors."""
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type A"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": {"value": 10},
                        },
                        "RGB-CODE": {"value": "255, 0, 0"},
                    }
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type A"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": {"value": "5.5 m2"},
                        },
                    }
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type B"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": {"value": 20},
                        },
                        "RGB-CODE": {"value": "#00ff00"},
                    }
                ),
            ),
            MockBase(
                family="Other Family",
                parameters={
                    "Type Name": {"value": "Ignored"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": {"value": 999},
                        },
                        "RGB-CODE": {"value": "0,0,255"},
                    }
                ),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root)

    # Sorted by descending area, so Type B should come first.
    assert data[0][0] == "Type B"
    assert data[0][2] == "#00ff00"
    assert data[0][3] == "56.3%"

    assert data[1][0] == "Type A"
    assert data[1][2] == "#ff0000"
    assert data[1][3] == "43.7%"

    total_share = data[0][1] + data[1][1]
    assert abs(total_share - 100) < 0.001


def test_extract_area_from_type_other_area_parameter():
    """Read AREA from type.parameters.other group, including scalar payloads."""
    root = MockBase(
        elements=[
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type C"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": {"value": "12.0"},
                        },
                        "RGB-CODE": {"value": "0, 0, 255"},
                    }
                ),
            ),
            MockBase(
                family="Program Block",
                parameters={
                    "Type Name": {"value": "Type D"},
                },
                type=MockBase(
                    parameters={
                        "other": {
                            "AREA": "8.0",
                        },
                        "RGB-CODE": {"value": "255, 255, 0"},
                    }
                ),
            ),
        ]
    )

    data = _extract_generic_model_type_data(root)
    labels = {item[0]: item for item in data}

    assert labels["Type C"][3] == "60.0%"
    assert labels["Type D"][3] == "40.0%"
