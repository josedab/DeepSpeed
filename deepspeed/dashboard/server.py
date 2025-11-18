# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Lightweight HTTP server for the observability dashboard.
"""

import json
import threading
import webbrowser
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import unquote

from deepspeed.utils import logger


class MetricsServer:
    """Lightweight metrics server for the observability dashboard.

    This server collects metrics from the training process and serves them
    via HTTP endpoints for visualization in a web browser.
    """

    def __init__(self, port=8080, host="localhost", max_history=10000,
                 update_interval_ms=1000, open_browser=False):
        """Initialize the metrics server.

        Args:
            port: Port number for the HTTP server
            host: Host address for the server
            max_history: Maximum number of data points to keep per metric
            update_interval_ms: Update interval for the dashboard UI
            open_browser: Whether to open browser automatically
        """
        self.port = port
        self.host = host
        self.max_history = max_history
        self.update_interval_ms = update_interval_ms
        self.open_browser = open_browser

        self.metrics = {}  # Current values: {name: {'value': v, 'step': s}}
        self.history = {}  # Time series: {name: deque([{'step': s, 'value': v}])}
        self._lock = threading.Lock()
        self._server = None
        self._thread = None
        self._running = False

    def start(self):
        """Start the server in a background thread."""
        if self._running:
            logger.warning("Dashboard server is already running")
            return

        try:
            self._server = HTTPServer(
                (self.host, self.port),
                self._create_handler()
            )
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                daemon=True
            )
            self._thread.start()
            self._running = True

            url = f"http://{self.host}:{self.port}"
            logger.info(f"Dashboard started: {url}")

            if self.open_browser:
                webbrowser.open(url)

        except OSError as e:
            logger.error(f"Failed to start dashboard server on port {self.port}: {e}")
            raise

    def stop(self):
        """Stop the server."""
        if self._server:
            self._server.shutdown()
            self._running = False
            logger.info("Dashboard server stopped")

    def record(self, name: str, value: float, step: int):
        """Record a metric value.

        Args:
            name: Metric name (e.g., 'Train/Samples/train_loss')
            value: Metric value
            step: Training step or sample count
        """
        with self._lock:
            self.metrics[name] = {'value': value, 'step': step}

            if name not in self.history:
                self.history[name] = deque(maxlen=self.max_history)
            self.history[name].append({'step': step, 'value': value})

    def get_metrics(self):
        """Get current metric values."""
        with self._lock:
            return dict(self.metrics)

    def get_history(self, name: str):
        """Get historical values for a metric."""
        with self._lock:
            if name in self.history:
                return list(self.history[name])
            return []

    def get_all_history(self):
        """Get all historical data."""
        with self._lock:
            return {name: list(values) for name, values in self.history.items()}

    def _create_handler(self):
        """Create the HTTP request handler class."""
        server = self

        class DashboardHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                # Suppress default logging to avoid cluttering training output
                pass

            def do_GET(self):
                if self.path == '/':
                    self._send_dashboard()
                elif self.path == '/api/metrics':
                    self._send_json(server.get_metrics())
                elif self.path == '/api/history':
                    self._send_json(server.get_all_history())
                elif self.path.startswith('/api/history/'):
                    name = unquote(self.path[13:])  # Remove '/api/history/'
                    self._send_json(server.get_history(name))
                elif self.path == '/api/config':
                    self._send_json({
                        'update_interval_ms': server.update_interval_ms,
                        'max_history': server.max_history
                    })
                else:
                    self.send_error(404, "Not Found")

            def _send_json(self, data):
                content = json.dumps(data).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', len(content))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(content)

            def _send_dashboard(self):
                content = DASHBOARD_HTML.replace(
                    '{{UPDATE_INTERVAL}}',
                    str(server.update_interval_ms)
                ).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', len(content))
                self.end_headers()
                self.wfile.write(content)

        return DashboardHandler


# Embedded Dashboard HTML
DASHBOARD_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DeepSpeed Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * {
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }

        h1 {
            margin: 0 0 20px 0;
            color: #2c3e50;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }

        .status {
            padding: 8px 16px;
            border-radius: 4px;
            font-size: 14px;
        }

        .status.connected {
            background-color: #d4edda;
            color: #155724;
        }

        .status.disconnected {
            background-color: #f8d7da;
            color: #721c24;
        }

        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }

        .metric-card {
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        .metric-name {
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }

        .metric-value {
            font-size: 28px;
            font-weight: bold;
            color: #2c3e50;
        }

        .metric-step {
            font-size: 11px;
            color: #999;
            margin-top: 5px;
        }

        .charts-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
        }

        .chart-card {
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        .chart {
            width: 100%;
            height: 300px;
        }

        .no-data {
            text-align: center;
            padding: 40px;
            color: #666;
        }

        @media (max-width: 768px) {
            .charts-container {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>DeepSpeed Training Dashboard</h1>
        <div id="status" class="status disconnected">Connecting...</div>
    </div>

    <div id="metrics-grid" class="metrics-grid">
        <div class="no-data">Waiting for metrics...</div>
    </div>

    <div id="charts-container" class="charts-container"></div>

    <script>
        const UPDATE_INTERVAL = {{UPDATE_INTERVAL}};
        let isConnected = false;
        let charts = {};

        // Metric display names and formatting
        const metricConfig = {
            'Train/Samples/train_loss': { name: 'Loss', format: v => v.toFixed(4), chart: true },
            'Train/Samples/lr': { name: 'Learning Rate', format: v => v.toExponential(2), chart: true },
            'Train/Samples/elapsed_time_ms_forward': { name: 'Forward (ms)', format: v => v.toFixed(1), chart: true },
            'Train/Samples/elapsed_time_ms_backward': { name: 'Backward (ms)', format: v => v.toFixed(1), chart: true },
            'Train/Samples/elapsed_time_ms_backward_inner': { name: 'Backward Inner (ms)', format: v => v.toFixed(1), chart: false },
            'Train/Samples/elapsed_time_ms_backward_allreduce': { name: 'AllReduce (ms)', format: v => v.toFixed(1), chart: false },
            'Train/Samples/elapsed_time_ms_step': { name: 'Step (ms)', format: v => v.toFixed(1), chart: true }
        };

        function getMetricConfig(name) {
            if (metricConfig[name]) {
                return metricConfig[name];
            }
            // Generate config for unknown metrics
            const shortName = name.split('/').pop().replace(/_/g, ' ');
            return {
                name: shortName.charAt(0).toUpperCase() + shortName.slice(1),
                format: v => typeof v === 'number' ? (Math.abs(v) < 0.01 ? v.toExponential(2) : v.toFixed(4)) : v,
                chart: true
            };
        }

        async function fetchMetrics() {
            try {
                const response = await fetch('/api/metrics');
                if (!response.ok) throw new Error('Failed to fetch metrics');
                const metrics = await response.json();
                updateStatus(true);
                updateMetricsDisplay(metrics);
                return metrics;
            } catch (error) {
                updateStatus(false);
                console.error('Error fetching metrics:', error);
                return null;
            }
        }

        async function fetchHistory() {
            try {
                const response = await fetch('/api/history');
                if (!response.ok) throw new Error('Failed to fetch history');
                return await response.json();
            } catch (error) {
                console.error('Error fetching history:', error);
                return null;
            }
        }

        function updateStatus(connected) {
            const statusEl = document.getElementById('status');
            if (connected) {
                statusEl.className = 'status connected';
                statusEl.textContent = 'Connected';
            } else {
                statusEl.className = 'status disconnected';
                statusEl.textContent = 'Disconnected';
            }
            isConnected = connected;
        }

        function updateMetricsDisplay(metrics) {
            const container = document.getElementById('metrics-grid');

            if (!metrics || Object.keys(metrics).length === 0) {
                container.innerHTML = '<div class="no-data">Waiting for metrics...</div>';
                return;
            }

            let html = '';
            for (const [name, data] of Object.entries(metrics)) {
                const config = getMetricConfig(name);
                const formattedValue = config.format(data.value);
                html += `
                    <div class="metric-card">
                        <div class="metric-name">${config.name}</div>
                        <div class="metric-value">${formattedValue}</div>
                        <div class="metric-step">Step: ${data.step.toLocaleString()}</div>
                    </div>
                `;
            }
            container.innerHTML = html;
        }

        function updateCharts(history) {
            const container = document.getElementById('charts-container');

            if (!history || Object.keys(history).length === 0) {
                return;
            }

            // Filter metrics that should be charted
            const chartMetrics = Object.entries(history).filter(([name, data]) => {
                const config = getMetricConfig(name);
                return config.chart && data.length > 0;
            });

            // Create chart containers if needed
            for (const [name, data] of chartMetrics) {
                const chartId = 'chart-' + name.replace(/[^a-zA-Z0-9]/g, '-');
                let chartDiv = document.getElementById(chartId);

                if (!chartDiv) {
                    const config = getMetricConfig(name);
                    const card = document.createElement('div');
                    card.className = 'chart-card';
                    card.innerHTML = `<div id="${chartId}" class="chart"></div>`;
                    container.appendChild(card);
                    chartDiv = document.getElementById(chartId);
                }

                // Update chart
                const config = getMetricConfig(name);
                const trace = {
                    x: data.map(p => p.step),
                    y: data.map(p => p.value),
                    type: 'scatter',
                    mode: 'lines',
                    name: config.name,
                    line: { width: 2 }
                };

                const layout = {
                    title: config.name,
                    xaxis: { title: 'Step' },
                    yaxis: { title: 'Value' },
                    margin: { t: 40, r: 20, b: 40, l: 60 },
                    showlegend: false
                };

                Plotly.react(chartId, [trace], layout, { responsive: true });
            }
        }

        async function update() {
            const metrics = await fetchMetrics();
            if (metrics) {
                const history = await fetchHistory();
                if (history) {
                    updateCharts(history);
                }
            }
        }

        // Initial update
        update();

        // Periodic updates
        setInterval(update, UPDATE_INTERVAL);
    </script>
</body>
</html>'''
