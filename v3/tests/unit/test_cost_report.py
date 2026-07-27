"""Unit tests for cost report data model."""

import pytest

from dubbing.models.cost_report import CostLineItem, CostReport


class TestCostLineItem:
    """Tests for CostLineItem dataclass."""

    def test_valid_creation(self):
        item = CostLineItem(
            service_name="Whisper API",
            quantity=2.1,
            unit="min",
            unit_rate_brl=0.20,
            total_brl=0.42,
        )
        assert item.service_name == "Whisper API"
        assert item.quantity == 2.1
        assert item.unit == "min"
        assert item.unit_rate_brl == 0.20
        assert item.total_brl == 0.42

    def test_zero_quantity_allowed(self):
        item = CostLineItem(
            service_name="Demucs",
            quantity=0.0,
            unit="run",
            unit_rate_brl=0.0,
            total_brl=0.0,
        )
        assert item.quantity == 0.0

    def test_empty_service_name_raises(self):
        with pytest.raises(ValueError, match="service_name must be non-empty"):
            CostLineItem(
                service_name="",
                quantity=1.0,
                unit="min",
                unit_rate_brl=0.10,
                total_brl=0.10,
            )

    def test_negative_quantity_raises(self):
        with pytest.raises(ValueError, match="quantity"):
            CostLineItem(
                service_name="Whisper API",
                quantity=-1.0,
                unit="min",
                unit_rate_brl=0.20,
                total_brl=0.0,
            )

    def test_empty_unit_raises(self):
        with pytest.raises(ValueError, match="unit must be non-empty"):
            CostLineItem(
                service_name="Whisper API",
                quantity=1.0,
                unit="",
                unit_rate_brl=0.20,
                total_brl=0.20,
            )

    def test_negative_rate_raises(self):
        with pytest.raises(ValueError, match="unit_rate_brl"):
            CostLineItem(
                service_name="Whisper API",
                quantity=1.0,
                unit="min",
                unit_rate_brl=-0.10,
                total_brl=0.0,
            )

    def test_negative_total_raises(self):
        with pytest.raises(ValueError, match="total_brl"):
            CostLineItem(
                service_name="Whisper API",
                quantity=1.0,
                unit="min",
                unit_rate_brl=0.20,
                total_brl=-0.20,
            )


class TestCostReport:
    """Tests for CostReport dataclass."""

    def test_default_creation(self):
        report = CostReport()
        assert report.items == []
        assert report.total_estimated_brl == 0.0
        assert report.total_actual_brl == 0.0
        assert report.warnings == []

    def test_add_item(self):
        report = CostReport()
        item = CostLineItem(
            service_name="Whisper API",
            quantity=2.1,
            unit="min",
            unit_rate_brl=0.20,
            total_brl=0.42,
        )
        report.add_item(item)
        assert len(report.items) == 1
        assert report.items[0].service_name == "Whisper API"

    def test_check_discrepancy_no_warning_when_within_threshold(self):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=11.5,  # 15% over — within 20% threshold
        )
        report.check_discrepancy()
        assert len(report.warnings) == 0

    def test_check_discrepancy_warning_when_exceeds_threshold(self):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=12.50,  # 25% over — exceeds 20% threshold
        )
        report.check_discrepancy()
        assert len(report.warnings) == 1
        assert "exceeded" in report.warnings[0].lower() or "Actual cost" in report.warnings[0]

    def test_check_discrepancy_exact_20_percent_no_warning(self):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=12.0,  # Exactly 20% — NOT > 20%
        )
        report.check_discrepancy()
        assert len(report.warnings) == 0

    def test_check_discrepancy_zero_estimate(self):
        """No warning when estimate is zero (avoid division by zero)."""
        report = CostReport(
            total_estimated_brl=0.0,
            total_actual_brl=5.0,
        )
        report.check_discrepancy()
        assert len(report.warnings) == 0

    def test_check_discrepancy_actual_less_than_estimate(self):
        """No warning when actual is less than estimate."""
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=7.0,
        )
        report.check_discrepancy()
        assert len(report.warnings) == 0
