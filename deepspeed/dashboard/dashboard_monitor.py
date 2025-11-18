# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Dashboard monitor implementation for the observability dashboard.
"""

from deepspeed.monitor.monitor import Monitor
from .server import MetricsServer


class DashboardMonitor(Monitor):
    """Monitor implementation that feeds metrics to the dashboard server.

    This integrates with DeepSpeed's existing monitoring infrastructure,
    receiving all training metrics and making them available via the
    built-in dashboard UI.
    """

    def __init__(self, dashboard_config):
        """Initialize the dashboard monitor.

        Args:
            dashboard_config: DashboardConfig instance with dashboard settings
        """
        super().__init__(dashboard_config)

        self.server = MetricsServer(
            port=dashboard_config.port,
            host=dashboard_config.host,
            max_history=dashboard_config.max_history,
            update_interval_ms=dashboard_config.update_interval_ms,
            open_browser=dashboard_config.open_browser
        )
        self.server.start()

    def write_events(self, event_list):
        """Write events to the dashboard.

        Args:
            event_list: List of tuples (label, value, step)
        """
        for event in event_list:
            if len(event) >= 3:
                label, value, step = event[0], event[1], event[2]
                # Convert value to float if needed
                try:
                    float_value = float(value)
                    self.server.record(label, float_value, step)
                except (TypeError, ValueError):
                    # Skip non-numeric values
                    pass

    def flush(self):
        """Flush any buffered data (no-op for dashboard)."""
        pass

    def shutdown(self):
        """Shutdown the dashboard server."""
        if self.server:
            self.server.stop()
