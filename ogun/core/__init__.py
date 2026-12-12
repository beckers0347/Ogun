"""Universal Qwen core: shared by every Ogun domain package (coding today, chat later).

Nothing in this package may import from ``ogun.coding`` or ``ogun.chat``.
"""

from .types import CodingOutcome, CommandResult, HardwareProfile, Message, PatchResult

__all__ = ["CodingOutcome", "CommandResult", "HardwareProfile", "Message", "PatchResult"]
