# RFC-0009: Observability Dashboard

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Build a lightweight, built-in observability dashboard for real-time training monitoring without requiring external tools like TensorBoard or WandB.

## Motivation

Current monitoring requires external tool setup:

```bash
# Current workflow
tensorboard --logdir=logs/  # Separate terminal
# Or
wandb login  # Account required
```

### Problems

1. **Setup friction:** External tools require installation and configuration
2. **Account requirements:** WandB/Comet need accounts
3. **Resource usage:** TensorBoard is heavy for simple monitoring
4. **Offline scenarios:** Cloud tools don't work in air-gapped environments

### Desired Experience

```bash
# Start training with built-in dashboard
deepspeed train.py --deepspeed_config ds_config.json --dashboard

# Open browser to http://localhost:8080
# See real-time metrics without any setup
```

## Detailed Design

### 1. Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Training       │────▶│  Metrics        │────▶│  Dashboard      │
│  Process        │     │  Server         │     │  UI (Browser)   │
│  (rank 0)       │     │  (localhost)    │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

### 2. Metrics Server

```python
# deepspeed/dashboard/server.py
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import threading
from collections import deque

class MetricsServer:
    """Lightweight metrics server for dashboard."""

    def __init__(self, port=8080, max_history=10000):
        self.port = port
        self.metrics = {}  # Current values
        self.history = {}  # Time series
        self.max_history = max_history
        self._lock = threading.Lock()

    def start(self):
        """Start server in background thread."""
        self._server = HTTPServer(
            ('localhost', self.port),
            self._create_handler()
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True
        )
        self._thread.start()
        print(f"Dashboard: http://localhost:{self.port}")

    def record(self, name: str, value: float, step: int):
        """Record metric value."""
        with self._lock:
            self.metrics[name] = {'value': value, 'step': step}

            if name not in self.history:
                self.history[name] = deque(maxlen=self.max_history)
            self.history[name].append({'step': step, 'value': value})

    def _create_handler(self):
        server = self

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/api/metrics':
                    self.send_json(server.metrics)
                elif self.path.startswith('/api/history/'):
                    name = self.path.split('/')[-1]
                    self.send_json(list(server.history.get(name, [])))
                elif self.path == '/':
                    self.send_dashboard()
                else:
                    super().do_GET()

            def send_json(self, data):
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def send_dashboard(self):
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(DASHBOARD_HTML.encode())

        return Handler
```

### 3. Dashboard UI

```html
<!-- Embedded in Python as DASHBOARD_HTML -->
<!DOCTYPE html>
<html>
<head>
    <title>DeepSpeed Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: system-ui; margin: 20px; }
        .metric-card {
            display: inline-block;
            padding: 20px;
            margin: 10px;
            border: 1px solid #ddd;
            border-radius: 8px;
        }
        .metric-value { font-size: 2em; font-weight: bold; }
        .chart { width: 100%; height: 300px; }
    </style>
</head>
<body>
    <h1>DeepSpeed Training Dashboard</h1>

    <div id="current-metrics">
        <div class="metric-card">
            <div>Loss</div>
            <div class="metric-value" id="loss">--</div>
        </div>
        <div class="metric-card">
            <div>Learning Rate</div>
            <div class="metric-value" id="lr">--</div>
        </div>
        <div class="metric-card">
            <div>Throughput</div>
            <div class="metric-value" id="throughput">--</div>
        </div>
    </div>

    <div id="loss-chart" class="chart"></div>
    <div id="throughput-chart" class="chart"></div>

    <script>
        async function update() {
            const metrics = await fetch('/api/metrics').then(r => r.json());

            if (metrics['Train/loss']) {
                document.getElementById('loss').textContent =
                    metrics['Train/loss'].value.toFixed(4);
            }
            // ... update other metrics

            // Update charts
            const lossHistory = await fetch('/api/history/Train%2Floss').then(r => r.json());
            Plotly.react('loss-chart', [{
                x: lossHistory.map(p => p.step),
                y: lossHistory.map(p => p.value),
                type: 'scatter',
                name: 'Loss'
            }], {title: 'Training Loss'});
        }

        setInterval(update, 1000);
        update();
    </script>
</body>
</html>
```

### 4. Engine Integration

```python
# deepspeed/runtime/engine.py

class DeepSpeedEngine:
    def __init__(self, ...):
        if config.dashboard_enabled:
            from deepspeed.dashboard import MetricsServer
            self._dashboard = MetricsServer(port=config.dashboard_port)
            self._dashboard.start()

    def _log_to_dashboard(self):
        if hasattr(self, '_dashboard'):
            self._dashboard.record('Train/loss', self._loss, self.global_steps)
            self._dashboard.record('Train/lr', self.get_lr()[0], self.global_steps)
            self._dashboard.record('Train/throughput', self._throughput, self.global_steps)
```

### 5. Configuration

```json
{
    "dashboard": {
        "enabled": true,
        "port": 8080,
        "update_interval": 1,
        "metrics": ["loss", "lr", "throughput", "memory"]
    }
}
```

## Implementation Plan

### Phase 1: Core Server (Weeks 1-2)
1. Implement MetricsServer
2. Create basic HTML dashboard
3. Real-time metric updates

### Phase 2: Visualizations (Weeks 3-4)
1. Add Plotly charts
2. Memory usage graphs
3. Multi-GPU support

### Phase 3: Advanced Features (Weeks 5-6)
1. Historical data persistence
2. Alert thresholds
3. Export to CSV/JSON

### Phase 4: Polish (Weeks 7-8)
1. Documentation
2. Styling and UX
3. Performance optimization

**Total Effort:** 8 weeks

## Success Criteria

- [ ] Dashboard starts with single config flag
- [ ] Real-time updates <1s latency
- [ ] Works offline (no external dependencies)
- [ ] Memory overhead <100MB
- [ ] CPU overhead <1%

## Backwards Compatibility

Fully backward compatible:
- Dashboard is opt-in via configuration
- Existing monitoring backends continue to work
- Can run alongside TensorBoard/WandB

## Alternatives Considered

### Alternative 1: Improve TensorBoard integration

Make TensorBoard setup easier.

**Rejected because:** Still requires separate tool, heavy dependency.

### Alternative 2: Terminal-based dashboard

Use ncurses/rich for terminal UI.

**Rejected because:** Limited visualization, harder to share.

### Alternative 3: Jupyter widget

Dashboard as Jupyter widget.

**Rejected because:** Requires Jupyter environment.

## Open Questions

1. **Should we support multi-node aggregation?**
   - **Recommendation:** Start with rank-0 only, add later

2. **What about persistence across restarts?**
   - **Recommendation:** Optional SQLite backend

3. **Security for exposed port?**
   - **Recommendation:** Localhost only by default, optional auth

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
