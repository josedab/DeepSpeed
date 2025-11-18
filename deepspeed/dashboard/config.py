# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Configuration for the built-in observability dashboard.
"""

from typing import List
from deepspeed.runtime.config_utils import DeepSpeedConfigModel


class DashboardConfig(DeepSpeedConfigModel):
    """Sets parameters for the built-in observability dashboard."""

    enabled: bool = False
    """ Whether the dashboard server is enabled. """

    port: int = 8080
    """ Port number for the dashboard HTTP server. """

    host: str = "localhost"
    """
    Host address for the dashboard server. Use 'localhost' for local-only access
    or '0.0.0.0' to allow external connections.
    """

    update_interval_ms: int = 1000
    """ Update interval in milliseconds for the dashboard UI. """

    max_history: int = 10000
    """ Maximum number of data points to keep in history per metric. """

    open_browser: bool = False
    """ Whether to automatically open the dashboard in a web browser on startup. """
