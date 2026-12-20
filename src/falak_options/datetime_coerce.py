# SPDX-License-Identifier: Apache-2.0
"""Explicit time-zone handling for input timestamps."""

import datetime


def ensure_utc_strict(
    value: datetime.datetime, *, field_name: str = "datetime"
) -> datetime.datetime:
    """Convert an aware timestamp to UTC.

    Args:
        value: The timestamp to normalize.
        field_name: Label used in validation errors.

    Returns:
        An aware datetime at the same instant in UTC.

    Raises:
        ValueError: If the timestamp is absent or naive.
        TypeError: If the value is of a different type.
    """
    if value is None:
        raise ValueError(f"{field_name} is required (got None)")
    if not isinstance(value, datetime.datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC)")
    return value.astimezone(datetime.UTC)
