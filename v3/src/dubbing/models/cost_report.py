"""Cost report data model."""

from dataclasses import dataclass, field


@dataclass
class CostLineItem:
    """A single cost line item for a service used during processing.

    Attributes:
        service_name: Name of the service (e.g., "Whisper API").
        quantity: Amount consumed (e.g., 2.1 minutes).
        unit: Unit of measurement (e.g., "min").
        unit_rate_brl: Rate per unit in BRL (e.g., 0.20).
        total_brl: Total cost in BRL for this line item (e.g., 0.42).
    """

    service_name: str
    quantity: float
    unit: str
    unit_rate_brl: float
    total_brl: float

    def __post_init__(self) -> None:
        """Validate cost line item data."""
        if not self.service_name or not self.service_name.strip():
            raise ValueError("service_name must be non-empty")
        if self.quantity < 0:
            raise ValueError(f"quantity ({self.quantity}) must be non-negative")
        if not self.unit or not self.unit.strip():
            raise ValueError("unit must be non-empty")
        if self.unit_rate_brl < 0:
            raise ValueError(f"unit_rate_brl ({self.unit_rate_brl}) must be non-negative")
        if self.total_brl < 0:
            raise ValueError(f"total_brl ({self.total_brl}) must be non-negative")


@dataclass
class CostReport:
    """Aggregate cost report for a pipeline run.

    Attributes:
        items: Individual cost line items per service.
        total_estimated_brl: Sum of estimated costs in BRL.
        total_actual_brl: Sum of actual costs incurred in BRL.
        warnings: Any cost-related warnings (e.g., actual > estimate by >20%).
    """

    items: list[CostLineItem] = field(default_factory=list)
    total_estimated_brl: float = 0.0
    total_actual_brl: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def add_item(self, item: CostLineItem) -> None:
        """Add a cost line item to the report."""
        self.items.append(item)

    def check_discrepancy(self) -> None:
        """Check if actual cost exceeds estimate by more than 20% and add warning."""
        if self.total_estimated_brl > 0:
            excess_ratio = (
                (self.total_actual_brl - self.total_estimated_brl)
                / self.total_estimated_brl
            )
            if excess_ratio > 0.20:
                self.warnings.append(
                    f"Actual cost (R$ {self.total_actual_brl:.2f}) exceeded "
                    f"estimate (R$ {self.total_estimated_brl:.2f}) by "
                    f"{excess_ratio * 100:.1f}%"
                )
