# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Built-in observability dashboard for real-time training monitoring.

This module provides a lightweight dashboard that runs without requiring
external tools like TensorBoard or WandB.
"""

from .config import DashboardConfig
from .server import MetricsServer
from .dashboard_monitor import DashboardMonitor

__all__ = ['DashboardConfig', 'MetricsServer', 'DashboardMonitor']
