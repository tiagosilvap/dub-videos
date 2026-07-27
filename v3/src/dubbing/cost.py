"""Cost estimation and reporting for API calls.

Provides the CostEstimator class that calculates estimated costs for
pipeline operations (transcription, translation, synthesis), formats
them for display, prompts user confirmation when needed, and reports
actual costs at completion with discrepancy warnings.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import click

from dubbing.config import CostRates
from dubbing.models.cost_report import CostLineItem, CostReport


class CostEstimator:
    """Estimates and reports costs for the dubbing pipeline.

    Uses CostRates configuration to calculate per-service costs and
    formats them for display in Brazilian Reais (R$).

    Args:
        rates: CostRates configuration with unit prices and exchange rate.
    """

    CONFIRMATION_THRESHOLD_BRL = Decimal("10.00")

    def __init__(self, rates: CostRates) -> None:
        self.rates = rates

    def estimate(
        self,
        audio_duration_seconds: float,
        estimated_char_count: int,
        mode: str = "full",
    ) -> CostReport:
        """Calculate cost estimate for the pipeline run.

        Args:
            audio_duration_seconds: Duration of the source audio in seconds.
            estimated_char_count: Estimated character count for translation/synthesis.
            mode: Pipeline mode — "full" or "subtitles-only".

        Returns:
            CostReport with estimated line items and total.
        """
        report = CostReport()

        # Transcription cost (per minute)
        duration_minutes = audio_duration_seconds / 60.0
        whisper_rate_brl = self._to_brl(Decimal(str(self.rates.whisper_per_minute)))
        whisper_total = self._round_brl(
            Decimal(str(duration_minutes)) * whisper_rate_brl
        )
        report.add_item(
            CostLineItem(
                service_name="Whisper API",
                quantity=float(self._round_quantity(Decimal(str(duration_minutes)))),
                unit="min",
                unit_rate_brl=float(whisper_rate_brl),
                total_brl=float(whisper_total),
            )
        )

        # Translation cost (per 1k tokens, estimated from char count)
        # Approximate: 1 token ≈ 4 chars for input, output roughly same size
        estimated_input_tokens = estimated_char_count / 4.0
        input_token_units = estimated_input_tokens / 1000.0
        gpt4o_input_rate_brl = self._to_brl(
            Decimal(str(self.rates.gpt4o_per_1k_input_tokens))
        )
        gpt4o_input_total = self._round_brl(
            Decimal(str(input_token_units)) * gpt4o_input_rate_brl
        )

        estimated_output_tokens = estimated_input_tokens  # roughly same
        output_token_units = estimated_output_tokens / 1000.0
        gpt4o_output_rate_brl = self._to_brl(
            Decimal(str(self.rates.gpt4o_per_1k_output_tokens))
        )
        gpt4o_output_total = self._round_brl(
            Decimal(str(output_token_units)) * gpt4o_output_rate_brl
        )

        translation_total = self._round_brl(gpt4o_input_total + gpt4o_output_total)
        translation_quantity = float(
            self._round_quantity(
                Decimal(str(input_token_units + output_token_units))
            )
        )
        # Combined rate per 1k tokens (weighted average for display)
        if translation_quantity > 0:
            translation_rate = float(
                self._round_brl(
                    Decimal(str(float(translation_total))) / Decimal(str(translation_quantity))
                )
            )
        else:
            translation_rate = 0.0

        report.add_item(
            CostLineItem(
                service_name="GPT-4o API",
                quantity=translation_quantity,
                unit="1k tokens",
                unit_rate_brl=translation_rate,
                total_brl=float(translation_total),
            )
        )

        # Synthesis cost (per 1k chars) — only in full mode
        if mode != "subtitles-only":
            char_units = estimated_char_count / 1000.0
            elevenlabs_rate_brl = self._to_brl(
                Decimal(str(self.rates.elevenlabs_per_1k_chars))
            )
            elevenlabs_total = self._round_brl(
                Decimal(str(char_units)) * elevenlabs_rate_brl
            )
            report.add_item(
                CostLineItem(
                    service_name="ElevenLabs API",
                    quantity=float(self._round_quantity(Decimal(str(char_units)))),
                    unit="1k chars",
                    unit_rate_brl=float(elevenlabs_rate_brl),
                    total_brl=float(elevenlabs_total),
                )
            )

        # Calculate total
        total = self._round_brl(
            sum(Decimal(str(item.total_brl)) for item in report.items)
        )
        report.total_estimated_brl = float(total)

        return report

    def format_report(self, report: CostReport) -> list[str]:
        """Format a cost report as a list of display strings.

        Args:
            report: CostReport to format.

        Returns:
            List of formatted strings, one per line item.
        """
        lines = []
        for item in report.items:
            lines.append(self.format_line_item(item))
        return lines

    def format_line_item(self, item: CostLineItem) -> str:
        """Format a single cost line item for display.

        Format: "Service - R$ X.XX (quantity @ R$ rate/unit)"

        Args:
            item: CostLineItem to format.

        Returns:
            Formatted string.
        """
        total_str = self._format_currency(item.total_brl)
        rate_str = self._format_currency(item.unit_rate_brl)
        quantity_str = self._format_quantity(item.quantity)
        return f"{item.service_name} - {total_str} ({quantity_str} @ {rate_str}/{item.unit})"

    def format_total(self, report: CostReport) -> str:
        """Format the total estimated cost.

        Args:
            report: CostReport with total.

        Returns:
            Formatted total string.
        """
        return f"Total estimado: {self._format_currency(report.total_estimated_brl)}"

    def check_confirmation_needed(self, report: CostReport) -> bool:
        """Check if user confirmation is needed based on cost threshold.

        Args:
            report: CostReport with estimated total.

        Returns:
            True if total > R$ 10.00, False otherwise.
        """
        total = Decimal(str(report.total_estimated_brl))
        return total > self.CONFIRMATION_THRESHOLD_BRL

    def prompt_confirmation(self, report: CostReport) -> bool:
        """Display cost report and prompt user for confirmation.

        Uses click.echo for output and click.confirm for the prompt.

        Args:
            report: CostReport to display.

        Returns:
            True if user confirms, False otherwise.
        """
        click.echo("\n--- Estimativa de Custo ---")
        for line in self.format_report(report):
            click.echo(f"  {line}")
        click.echo(f"  {self.format_total(report)}")
        click.echo("")

        return click.confirm(
            f"O custo estimado ({self._format_currency(report.total_estimated_brl)}) "
            f"excede R$ 10.00. Deseja continuar?",
            default=False,
        )

    def report_actual(self, report: CostReport) -> None:
        """Display actual costs at pipeline completion and check discrepancy.

        Emits a warning if actual cost exceeds estimate by > 20%.

        Args:
            report: CostReport with actual total set.
        """
        click.echo("\n--- Custo Real ---")
        click.echo(
            f"  Custo total: {self._format_currency(report.total_actual_brl)}"
        )

        report.check_discrepancy()

        if report.warnings:
            for warning in report.warnings:
                click.echo(click.style(f"  ⚠ {warning}", fg="yellow"))

    # --- Private helpers ---

    def _to_brl(self, usd_value: Decimal) -> Decimal:
        """Convert a USD value to BRL using the configured exchange rate."""
        return usd_value * Decimal(str(self.rates.usd_to_brl))

    def _round_brl(self, value: Decimal) -> Decimal:
        """Round a Decimal to 2 decimal places using half-up rounding."""
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def _round_quantity(self, value: Decimal) -> Decimal:
        """Round a quantity to 1 decimal place for display."""
        return value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)

    def _format_currency(self, value: float) -> str:
        """Format a float as R$ X.XX with exactly 2 decimal places, half-up rounding."""
        d = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"R$ {d}"

    def _format_quantity(self, value: float) -> str:
        """Format a quantity value, removing trailing zeros."""
        d = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        # Remove trailing zeros but keep at least one decimal for clarity
        normalized = d.normalize()
        # If it's a whole number, show with .0 for readability
        if normalized == normalized.to_integral_value():
            return f"{normalized}.0"
        return str(normalized)
