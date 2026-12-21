"""The second look must not undo a planned fix, and a repair must not rewrite the docstrings used as the spec.

The findings below are the ones version 14 wrote on the "totals" and "dates" benchmark tasks."""
from ogun.coding.loop import _NOT_A_DEFECT, _reverts_planned, keep_docstrings


def test_finding_that_says_no_defect_is_not_a_finding():
    # Written by version 15 on "totals"; it sent a correct change into a needless repair.
    line = ("DEFECT: invoice.py: total: single_item_below_threshold | before: 54.0 | after: 54.0 (unchanged, but "
            "discount logic changed for >=100, no defect here) -> Wait, let's look closer.")
    assert _NOT_A_DEFECT.search(line)

TOTALS_PLANNED = """FIX: __init__: Mutable default argument `lines=[]` causes state sharing -> Use `lines=None`
FIX: discount: Condition `> 100` excludes 100, but docstring says "100 or more" -> Change to `>= 100`
FIX: total: Applies tax before discount -> Calculate after_discount first"""

TOTALS_OBSERVED = """CASE empty_invoice | before: 0.0 | after: 0.0
CASE single_item_at_threshold | before: 108.0 | after: 97.2
CASE discount_boundary_change | before: 100.0 | after: 100.0
CASE tax_calculation_order | before: 100.0 | after: 90.0"""

DATES_PLANNED = """FIX: next_billing: timedelta(days=30) does not handle month lengths -> manual month increment
FIX: parse: unpacks `y, d, m` instead of `y, m, d` -> unpack as `y, m, d`
FIX: days_left: returns 0 when `today == end` but docstring says "including today" -> return `(end - today).days + 1`"""

DATES_OBSERVED = """CASE next_billing_normal | before: datetime.date(2023, 2, 14) [0.09 s] | after: datetime.date(2023, 2, 15)
CASE next_billing_monthly_variations | before: datetime.date(2023, 3, 2) | after: datetime.date(2023, 2, 28)
CASE days_left_normal | before: 4 | after: 5
CASE days_left_expired | before: -5 | after: 0
CASE days_left_zero_span | before: 0 | after: 1"""


def test_totals_finding_that_asks_for_the_old_total_is_dropped():
    defect = "DEFECT: invoice.py Invoice.total: Input subtotal=100 tax=0, before: 100.0 after: 90.0, should be 100.0"
    assert _reverts_planned(defect, TOTALS_PLANNED, TOTALS_OBSERVED)
    assert _reverts_planned(defect, TOTALS_PLANNED, "")  # the finding quotes before and after itself


def test_dates_findings_that_undo_days_left_are_dropped():
    for defect in (
        "DEFECT: dates.py/days_left: input today=2023-10-01, end=2023-10-05 returns 5, docstring implies 4 days left",
        "DEFECT: dates.py/days_left: input today=2023-10-05, end=2023-10-05 returns 1, docstring implies 0 once expired",
    ):
        assert _reverts_planned(defect, DATES_PLANNED, DATES_OBSERVED), defect


def test_findings_that_ask_for_something_new_are_kept():
    defect = ("DEFECT: dates.py/next_billing: input datetime.date(2023, 2, 14) returns 2023-02-15, "
              "should return 2023-03-14")
    assert not _reverts_planned(defect, DATES_PLANNED, DATES_OBSERVED)


def test_findings_on_unplanned_functions_are_kept():
    defect = "DEFECT: invoice.py subtotal: input [] returns 0, should be 100"
    assert not _reverts_planned(defect, TOTALS_PLANNED, TOTALS_OBSERVED)
    assert not _reverts_planned("DEFECT: total: should be 100.0", "", TOTALS_OBSERVED)


ORIGINAL = '''"""Billing dates."""


def days_left(today, end):
    """Days left including today; 0 once the end has passed."""
    return (end - today).days


class Plan:
    """A plan."""

    def renew(self):
        """Renew for one more month."""
        return 1
'''


def test_rewritten_docstrings_are_put_back_and_code_kept():
    changed = ORIGINAL.replace(
        '"""Days left including today; 0 once the end has passed."""',
        '"""Days left, not counting today."""\n    # caf\u00e9',
    ).replace("return (end - today).days", "return max((end - today).days + 1, 0)").replace(
        '"""Renew for one more month."""', '"""Renew.\n\n        Longer text.\n        """')
    kept, names = keep_docstrings(ORIGINAL, changed)
    assert names == ["Plan.renew", "days_left"]
    assert '"""Days left including today; 0 once the end has passed."""' in kept
    assert '"""Renew for one more month."""' in kept
    assert "return max((end - today).days + 1, 0)" in kept
    assert "caf\u00e9" in kept


def test_new_docstrings_and_unchanged_files_are_left_alone():
    assert keep_docstrings(ORIGINAL, ORIGINAL) == (ORIGINAL, [])
    added = ORIGINAL + '\n\ndef extra():\n    """New."""\n'
    assert keep_docstrings(ORIGINAL, added) == (added, [])
    assert keep_docstrings(ORIGINAL, "def broken(:\n") == ("def broken(:\n", [])
