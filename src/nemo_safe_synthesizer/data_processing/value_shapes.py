# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Value-shape checks shared by column classification and PII replacement.

Rule-based classification uses them to recognize IP address and card number columns, and PII
replacement to find these values in text and to check the replacements it generates.
"""

from __future__ import annotations

import ipaddress
import string

from stdnum import luhn

__all__ = ["is_ipv4", "is_ipv6", "is_luhn_valid"]


def is_ipv4(value: str) -> bool:
    """Return whether ``value`` is an IPv4 address."""
    try:
        ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return True


def is_ipv6(value: str) -> bool:
    """Return whether ``value``, with any enclosing URL brackets removed, is an IPv6 address."""
    try:
        ipaddress.IPv6Address(value.strip("[]"))
    except ValueError:
        return False
    return True


def is_luhn_valid(value: str) -> bool:
    """Return whether the ASCII digits in ``value``, ignoring separators such as spaces and dashes, pass the Luhn check.

    Example:
        ``is_luhn_valid("4111 1111 1111 1111")`` is ``True``.
    """
    digits = "".join(character for character in value if character in string.digits)
    return len(digits) >= 2 and luhn.is_valid(digits)
