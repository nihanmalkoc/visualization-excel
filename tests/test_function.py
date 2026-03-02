"""Run integration tests with a speckle server."""

import pandas as pd
from speckle_automate import (
    AutomationContext,
    AutomationRunData,
    AutomationStatus,
    run_function,
)
from speckle_automate.fixtures import *  # noqa: F403

from main import FunctionInputs, automate_function


def test_function_run(
    test_automation_run_data: AutomationRunData,
    test_automation_token: str,
    tmp_path,
):
    """Run an integration test for the automate function."""
    excel_file = tmp_path / "chart_input.xlsx"
    pd.DataFrame(
        {
            "Category": ["Walls", "Floors", "Doors"],
            "Area": [120.0, 90.0, 30.0],
        }
    ).to_excel(excel_file, index=False)

    automation_context = AutomationContext.initialize(
        test_automation_run_data, test_automation_token
    )
    automate_sdk = run_function(
        automation_context,
        automate_function,
        FunctionInputs(
            excel_path_or_url=str(excel_file),
            sheet_name=0,
            label_column="Category",
            value_column="Area",
            chart_title="Test Chart",
        ),
    )

    assert automate_sdk.run_status == AutomationStatus.SUCCEEDED
