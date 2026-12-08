import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    """Small representative dataset covering all five metric functions.

    6 employees across 3 departments. Chosen so every function produces
    a clean, hand-verifiable result:

      emp | dept  | overtime | income | satisfaction | attrition
      ----+-------+----------+--------+--------------+----------
        1 | Sales |   Yes    |  4000  |      1       |   Yes
        2 | Sales |   No     |  8000  |      4       |   No
        3 | HR    |   No     |  7000  |      3       |   No
        4 | HR    |   Yes    |  3000  |      2       |   Yes
        5 | IT    |   Yes    |  5000  |      2       |   Yes
        6 | IT    |   No     |  9000  |      4       |   No
    """
    return pd.DataFrame({
        "employee_id":      [1,       2,      3,     4,     5,     6],
        "department":       ["Sales", "Sales","HR",  "HR",  "IT",  "IT"],
        "overtime":         ["Yes",   "No",   "No",  "Yes", "Yes", "No"],
        "monthly_income":   [4000,    8000,   7000,  3000,  5000,  9000],
        "job_satisfaction": [1,       4,      3,     2,     2,     4],
        "attrition":        ["Yes",   "No",   "No",  "Yes", "Yes", "No"],
    })


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_half_leave(sample_df):
    # 3 of 6 employees left → 50%
    assert attrition_rate(sample_df) == 50.0


def test_attrition_rate_all_leave():
    df = pd.DataFrame({
        "employee_id": [1, 2],
        "attrition": ["Yes", "Yes"],
    })
    assert attrition_rate(df) == 100.0


def test_attrition_rate_none_leave():
    df = pd.DataFrame({
        "employee_id": [1, 2],
        "attrition": ["No", "No"],
    })
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_calculates_rates(sample_df):
    # Sales: 1/2 = 50%  |  HR: 1/2 = 50%  |  IT: 1/2 = 50%
    result = attrition_by_department(sample_df)
    rates = result.set_index("department")["attrition_rate"]
    assert rates["Sales"] == 50.0
    assert rates["HR"] == 50.0
    assert rates["IT"] == 50.0


def test_attrition_by_department_sorted_descending():
    # Sales has 100% attrition, HR has 50% — Sales must appear first
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4],
        "department":  ["Sales", "Sales", "HR", "HR"],
        "attrition":   ["Yes",   "Yes",   "No", "Yes"],
    })
    result = attrition_by_department(df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_calculates_rates(sample_df):
    # Overtime Yes: emps 1, 4, 5 — all left → 100%
    # Overtime No:  emps 2, 3, 6 — none left → 0%
    result = attrition_by_overtime(sample_df)
    rates = result.set_index("overtime")["attrition_rate"]
    assert rates["Yes"] == 100.0
    assert rates["No"] == 0.0


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_calculates_correctly(sample_df):
    # Leavers (Yes): 4000, 3000, 5000 → avg 4000.0
    # Stayers  (No): 8000, 7000, 9000 → avg 8000.0
    result = average_income_by_attrition(sample_df)
    avgs = result.set_index("attrition")["avg_monthly_income"]
    assert avgs["Yes"] == 4000.0
    assert avgs["No"] == 8000.0


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_per_group(sample_df):
    # Rate must be leavers / employees-in-group, not leavers / company-total.
    # Sat 1: emp 1 (Yes)       → 1/1 = 100%
    # Sat 2: emp 4, 5 (Yes×2)  → 2/2 = 100%
    # Sat 3: emp 3 (No)        → 0/1 =   0%
    # Sat 4: emp 2, 6 (No×2)   → 0/2 =   0%
    result = satisfaction_summary(sample_df)
    rates = result.set_index("job_satisfaction")["attrition_rate"]
    assert rates[1] == 100.0
    assert rates[2] == 100.0
    assert rates[3] == 0.0
    assert rates[4] == 0.0


def test_satisfaction_summary_sorted_ascending(sample_df):
    result = satisfaction_summary(sample_df)
    levels = list(result["job_satisfaction"])
    assert levels == sorted(levels)
