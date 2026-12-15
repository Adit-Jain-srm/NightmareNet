"""Shared utilities for model export."""

from typing import Any


def unwrap_output(out: Any) -> Any:
    """Extract the primary tensor from a common model output container.

    Args:
        out: Model result. Objects with a ``logits`` attribute use that value;
            dictionaries and tuples use their first value or element. Other
            values are returned unchanged.

    Returns:
        The ``logits`` value, first dictionary value, first tuple element, or
        the original input when it is not one of those container shapes.

    Raises:
        IndexError: If ``out`` is an empty dictionary or tuple.

    Side Effects:
        None.
    """
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, dict):
        return out[list(out.keys())[0]]
    if isinstance(out, tuple):
        return out[0]
    return out
