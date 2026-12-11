"""Hardware integration boundaries for the prototype inspection workflow.

This module defines connection contracts only. No scanner, sensor, encoder, or
sorting signal is generated or claimed as connected by the prototype.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class HardwareUnavailable(RuntimeError):
    """Raised when a physical industrial device has no configured adapter."""


class BarcodeScanner(Protocol):
    def read_identifier(self) -> str | None: ...


class ProximitySensor(Protocol):
    def component_present(self) -> bool: ...


class ConveyorEncoder(Protocol):
    def component_position(self) -> int | None: ...


class SortingController(Protocol):
    def request_sort(self, component_id: str, route: str) -> str: ...


@dataclass(frozen=True)
class HardwareStatus:
    barcode_scanner: str = "Not connected"
    proximity_sensor: str = "Not connected"
    conveyor_encoder: str = "Not connected"
    microcontroller: str = "Not connected"
    sorting_controller: str = "Not connected"
    mode: str = "Prototype · manual input"


def hardware_status() -> HardwareStatus:
    """Return truthful prototype connectivity until real adapters are installed."""
    return HardwareStatus()
