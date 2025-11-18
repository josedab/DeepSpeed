# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Triton version compatibility utilities for sparse attention.

This module provides utilities for checking triton version compatibility
and handling API differences between triton versions.
"""

import logging

logger = logging.getLogger(__name__)


def get_triton_version():
    """
    Get the installed triton version.

    Returns:
        tuple: (major, minor, patch) version tuple, or None if triton is not installed
    """
    try:
        import triton
        version_str = triton.__version__
        parts = version_str.split('.')
        major = int(parts[0]) if len(parts) > 0 else 0
        minor = int(parts[1]) if len(parts) > 1 else 0
        patch = int(parts[2].split('+')[0].split('-')[0]) if len(parts) > 2 else 0
        return (major, minor, patch)
    except ImportError:
        return None
    except (ValueError, AttributeError):
        return None


def check_triton_version(min_version=(2, 0, 0)):
    """
    Check if the installed triton version meets the minimum requirement.

    Args:
        min_version: Tuple of (major, minor, patch) representing minimum version

    Returns:
        bool: True if triton version meets requirement, False otherwise
    """
    version = get_triton_version()
    if version is None:
        return False
    return version >= min_version


def is_triton_available():
    """
    Check if triton is available for use.

    Returns:
        bool: True if triton is installed and meets minimum version requirements
    """
    return check_triton_version(min_version=(2, 0, 0))


def get_triton_version_string():
    """
    Get triton version as a string.

    Returns:
        str: Version string like "2.1.0" or "not installed"
    """
    try:
        import triton
        return triton.__version__
    except ImportError:
        return "not installed"


def require_triton():
    """
    Decorator/context manager to require triton for a function.

    Raises:
        ImportError: If triton is not installed or version is too old
    """
    if not is_triton_available():
        version = get_triton_version_string()
        raise ImportError(
            f"Sparse attention requires triton>=2.0.0, "
            f"but found: {version}. "
            f"Please install with: pip install deepspeed[sparse_attn]"
        )


# Version compatibility constants
MINIMUM_TRITON_VERSION = (2, 0, 0)
RECOMMENDED_TRITON_VERSION = (2, 1, 0)


def print_triton_info():
    """Print triton installation information for debugging."""
    version = get_triton_version_string()
    is_available = is_triton_available()
    logger.info(f"Triton version: {version}")
    logger.info(f"Triton available for sparse attention: {is_available}")
    return {
        "version": version,
        "available": is_available,
        "minimum_required": ".".join(map(str, MINIMUM_TRITON_VERSION)),
        "recommended": ".".join(map(str, RECOMMENDED_TRITON_VERSION))
    }
