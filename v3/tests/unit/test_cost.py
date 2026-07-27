"""Unit tests for the CostEstimator class."""

from decimal import Decimal
from unittest.mock import patch

import pytest

from dubbing.config import CostRates
from dubbing.cost import CostEstimator
from dubbing.models.cost_report import CostLineItem, CostReport


@pytest.fixture
def default_rates() -> CostRates:
    """Default cost rates for testing."""
    return CostRates(
        whisper_per_minute=0.20,
        gpt4o_per_1k_input_tokens=0.0175,
        gpt4o_per_1k_output_tokens=0.07,
        elevenlabs_per_1k_chars=0.30,
        usd_to_brl=5.50,
    )


@pytest.fixture
def estimator(default_rates: CostRates) -> CostEstimator:
    """CostEstimator instance with default rates."""
    return CostEstimator(default_rates)


class TestCostEstimatorEstimate:
    """Tests for CostEstimator.estimate()."""

    def test_full_mode_includes_all_three_services(self, estimator: CostEstimator):
        report = estimator.estimate(
            audio_duration_seconds=120.0,
            estimated_char_count=5000,
            mode="full",
        )
        service_names = [item.service_name for item in report.items]
        assert "Whisper API" in service_names
        assert "GPT-4o API" in service_names
        assert "ElevenLabs API" in service_names
        assert len(report.items) == 3

    def test_subtitles_only_mode_excludes_synthesis(self, estimator: CostEstimator):
        report = estimator.estimate(
            audio_duration_seconds=120.0,
            estimated_char_count=5000,
            mode="subtitles-only",
        )
        service_names = [item.service_name for item in report.items]
        assert "Whisper API" in service_names
        assert "GPT-4o API" in service_names
        assert "ElevenLabs API" not in service_names
        assert len(report.items) == 2

    def test_transcription_cost_calculation(self, estimator: CostEstimator):
        # 2 minutes at $0.20/min USD * 5.50 BRL/USD = R$ 2.20
        report = estimator.estimate(
            audio_duration_seconds=120.0,
            estimated_char_count=0,
            mode="subtitles-only",
        )
        whisper_item = next(i for i in report.items if i.service_name == "Whisper API")
        assert whisper_item.quantity == 2.0
        assert whisper_item.unit == "min"
        # Rate: 0.20 * 5.50 = 1.10 BRL/min
        assert whisper_item.unit_rate_brl == 1.10
        # Total: 2.0 * 1.10 = 2.20
        assert whisper_item.total_brl == 2.20

    def test_synthesis_cost_calculation(self, estimator: CostEstimator):
        # 2000 chars = 2.0 units of 1k chars
        # Rate: $0.30/1k_chars * 5.50 = R$ 1.65/1k_chars
        # Total: 2.0 * 1.65 = R$ 3.30
        report = estimator.estimate(
            audio_duration_seconds=60.0,
            estimated_char_count=2000,
            mode="full",
        )
        elevenlabs_item = next(
            i for i in report.items if i.service_name == "ElevenLabs API"
        )
        assert elevenlabs_item.quantity == 2.0
        assert elevenlabs_item.unit == "1k chars"
        assert elevenlabs_item.unit_rate_brl == 1.65
        assert elevenlabs_item.total_brl == 3.30

    def test_total_estimated_brl_is_sum_of_items(self, estimator: CostEstimator):
        report = estimator.estimate(
            audio_duration_seconds=60.0,
            estimated_char_count=1000,
            mode="full",
        )
        item_total = sum(Decimal(str(item.total_brl)) for item in report.items)
        report_total = Decimal(str(report.total_estimated_brl))
        # Allow rounding tolerance
        assert abs(item_total - report_total) <= Decimal("0.01")

    def test_zero_duration_and_chars(self, estimator: CostEstimator):
        report = estimator.estimate(
            audio_duration_seconds=0.0,
            estimated_char_count=0,
            mode="full",
        )
        assert report.total_estimated_brl == 0.0
        for item in report.items:
            assert item.total_brl == 0.0

    def test_half_up_rounding(self):
        """Verify half-up rounding for costs at the boundary."""
        # Use rates that produce values needing half-up rounding
        # 0.005 should round UP to 0.01 with half-up rounding
        rates = CostRates(
            whisper_per_minute=0.20,
            gpt4o_per_1k_input_tokens=0.0175,
            gpt4o_per_1k_output_tokens=0.07,
            elevenlabs_per_1k_chars=0.30,
            usd_to_brl=1.0,  # 1:1 for simpler math
        )
        estimator = CostEstimator(rates)
        # 0.025 minutes at $0.20/min = $0.005 -> rounds to R$ 0.01 (half-up)
        report = estimator.estimate(
            audio_duration_seconds=1.5,  # 0.025 min
            estimated_char_count=0,
            mode="subtitles-only",
        )
        whisper_item = next(i for i in report.items if i.service_name == "Whisper API")
        # 0.025 * 0.20 = 0.005 → rounds half-up to 0.01
        assert whisper_item.total_brl == 0.01


class TestCostEstimatorFormat:
    """Tests for formatting methods."""

    def test_format_line_item(self, estimator: CostEstimator):
        item = CostLineItem(
            service_name="Whisper API",
            quantity=2.1,
            unit="min",
            unit_rate_brl=1.10,
            total_brl=2.31,
        )
        result = estimator.format_line_item(item)
        assert result == "Whisper API - R$ 2.31 (2.1 @ R$ 1.10/min)"

    def test_format_line_item_whole_number_quantity(self, estimator: CostEstimator):
        item = CostLineItem(
            service_name="ElevenLabs API",
            quantity=3.0,
            unit="1k chars",
            unit_rate_brl=1.65,
            total_brl=4.95,
        )
        result = estimator.format_line_item(item)
        assert result == "ElevenLabs API - R$ 4.95 (3.0 @ R$ 1.65/1k chars)"

    def test_format_report_returns_list_of_strings(self, estimator: CostEstimator):
        report = estimator.estimate(
            audio_duration_seconds=120.0,
            estimated_char_count=5000,
            mode="full",
        )
        lines = estimator.format_report(report)
        assert isinstance(lines, list)
        assert len(lines) == 3
        for line in lines:
            assert isinstance(line, str)
            assert "R$" in line
            assert "@" in line

    def test_format_currency_exactly_two_decimals(self, estimator: CostEstimator):
        # Test that formatting always shows exactly 2 decimal places
        result = estimator._format_currency(1.5)
        assert result == "R$ 1.50"

        result = estimator._format_currency(0.1)
        assert result == "R$ 0.10"

        result = estimator._format_currency(10.0)
        assert result == "R$ 10.00"

    def test_format_total(self, estimator: CostEstimator):
        report = CostReport(total_estimated_brl=15.50)
        result = estimator.format_total(report)
        assert result == "Total estimado: R$ 15.50"


class TestCostEstimatorConfirmation:
    """Tests for check_confirmation_needed and prompt_confirmation."""

    def test_confirmation_needed_above_threshold(self, estimator: CostEstimator):
        report = CostReport(total_estimated_brl=10.01)
        assert estimator.check_confirmation_needed(report) is True

    def test_confirmation_not_needed_at_threshold(self, estimator: CostEstimator):
        report = CostReport(total_estimated_brl=10.00)
        assert estimator.check_confirmation_needed(report) is False

    def test_confirmation_not_needed_below_threshold(self, estimator: CostEstimator):
        report = CostReport(total_estimated_brl=9.99)
        assert estimator.check_confirmation_needed(report) is False

    def test_confirmation_not_needed_zero(self, estimator: CostEstimator):
        report = CostReport(total_estimated_brl=0.0)
        assert estimator.check_confirmation_needed(report) is False

    @patch("dubbing.cost.click.confirm", return_value=True)
    @patch("dubbing.cost.click.echo")
    def test_prompt_confirmation_user_confirms(
        self, mock_echo, mock_confirm, estimator: CostEstimator
    ):
        report = CostReport(total_estimated_brl=15.50)
        report.items = [
            CostLineItem("Whisper API", 2.0, "min", 1.10, 2.20),
        ]
        result = estimator.prompt_confirmation(report)
        assert result is True
        mock_confirm.assert_called_once()

    @patch("dubbing.cost.click.confirm", return_value=False)
    @patch("dubbing.cost.click.echo")
    def test_prompt_confirmation_user_declines(
        self, mock_echo, mock_confirm, estimator: CostEstimator
    ):
        report = CostReport(total_estimated_brl=15.50)
        report.items = [
            CostLineItem("Whisper API", 2.0, "min", 1.10, 2.20),
        ]
        result = estimator.prompt_confirmation(report)
        assert result is False


class TestCostEstimatorReportActual:
    """Tests for report_actual method."""

    @patch("dubbing.cost.click.echo")
    def test_report_actual_no_warning(self, mock_echo, estimator: CostEstimator):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=11.0,  # 10% over — within threshold
        )
        estimator.report_actual(report)
        # Should display actual cost
        calls = [str(c) for c in mock_echo.call_args_list]
        assert any("R$ 11.00" in c for c in calls)
        # No warning
        assert len(report.warnings) == 0

    @patch("dubbing.cost.click.style", return_value="styled_warning")
    @patch("dubbing.cost.click.echo")
    def test_report_actual_with_discrepancy_warning(
        self, mock_echo, mock_style, estimator: CostEstimator
    ):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=13.0,  # 30% over — exceeds threshold
        )
        estimator.report_actual(report)
        assert len(report.warnings) == 1
        assert "exceeded" in report.warnings[0].lower() or "Actual cost" in report.warnings[0]
        # Warning should be echoed with styling
        mock_style.assert_called_once()

    @patch("dubbing.cost.click.echo")
    def test_report_actual_exact_20_percent_no_warning(
        self, mock_echo, estimator: CostEstimator
    ):
        report = CostReport(
            total_estimated_brl=10.0,
            total_actual_brl=12.0,  # Exactly 20% — NOT > 20%
        )
        estimator.report_actual(report)
        assert len(report.warnings) == 0


class TestCostEstimatorEdgeCases:
    """Edge case tests."""

    def test_very_short_audio(self, estimator: CostEstimator):
        """1 second of audio should produce a valid cost."""
        report = estimator.estimate(
            audio_duration_seconds=1.0,
            estimated_char_count=10,
            mode="full",
        )
        assert report.total_estimated_brl >= 0.0
        assert all(item.total_brl >= 0.0 for item in report.items)

    def test_very_long_audio(self, estimator: CostEstimator):
        """3 hours of audio should work without errors."""
        report = estimator.estimate(
            audio_duration_seconds=10800.0,  # 3 hours
            estimated_char_count=500000,
            mode="full",
        )
        assert report.total_estimated_brl > 0.0

    def test_custom_exchange_rate(self):
        """Custom exchange rate should be applied correctly."""
        rates = CostRates(
            whisper_per_minute=0.20,
            gpt4o_per_1k_input_tokens=0.0175,
            gpt4o_per_1k_output_tokens=0.07,
            elevenlabs_per_1k_chars=0.30,
            usd_to_brl=6.00,
        )
        estimator = CostEstimator(rates)
        report = estimator.estimate(
            audio_duration_seconds=60.0,
            estimated_char_count=0,
            mode="subtitles-only",
        )
        whisper_item = next(i for i in report.items if i.service_name == "Whisper API")
        # 1 min * $0.20 * 6.00 = R$ 1.20
        assert whisper_item.unit_rate_brl == 1.20
        assert whisper_item.total_brl == 1.20
