# RFC-0006: Add Structured Logging

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Implement structured (JSON) logging with correlation IDs to enable better debugging, monitoring, and log aggregation in distributed training.

## Motivation

Current logging is text-based and hard to analyze at scale:

```python
# Current output
[2024-01-15 10:30:45] [INFO] [engine.py:234:step] Completed step 1000
[2024-01-15 10:30:45] [INFO] [engine.py:235:step] Loss: 2.345
```

### Problems

1. **Hard to query:** Cannot easily filter by step, rank, or component
2. **No correlation:** Cannot trace operations across ranks
3. **Poor aggregation:** Log aggregators (ELK, Datadog) need parsing
4. **Missing context:** No structured metadata for debugging

### Desired Output

```json
{
  "timestamp": "2024-01-15T10:30:45.123Z",
  "level": "INFO",
  "component": "engine",
  "event": "step_complete",
  "correlation_id": "train-abc123",
  "rank": 0,
  "world_size": 8,
  "data": {
    "global_step": 1000,
    "loss": 2.345,
    "lr": 1e-4,
    "throughput": 3450
  }
}
```

## Detailed Design

### 1. Structured Logger

```python
# deepspeed/utils/structured_logging.py
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

class StructuredLogger:
    """Logger that outputs JSON-formatted log entries."""

    def __init__(self, name: str, correlation_id: Optional[str] = None):
        self.name = name
        self.correlation_id = correlation_id or self._generate_id()
        self._logger = logging.getLogger(name)

    def log(self, level: str, event: str, **data):
        """Log structured event with metadata."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level.upper(),
            "component": self.name,
            "event": event,
            "correlation_id": self.correlation_id,
            "rank": dist.get_rank() if dist.is_initialized() else 0,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "data": data
        }

        self._logger.log(
            getattr(logging, level.upper()),
            json.dumps(entry)
        )

    def info(self, event: str, **data):
        self.log("info", event, **data)

    def warning(self, event: str, **data):
        self.log("warning", event, **data)

    def error(self, event: str, **data):
        self.log("error", event, **data)

    def with_context(self, **context) -> 'StructuredLogger':
        """Create child logger with additional context."""
        child = StructuredLogger(self.name, self.correlation_id)
        child._default_context = {**self._default_context, **context}
        return child
```

### 2. Engine Integration

```python
# deepspeed/runtime/engine.py

class DeepSpeedEngine:
    def __init__(self, ...):
        self._logger = StructuredLogger(
            "deepspeed.engine",
            correlation_id=config.get('correlation_id')
        )

    def step(self, lr_kwargs=None):
        # ... existing logic ...

        if self.is_gradient_accumulation_boundary():
            self._logger.info(
                "step_complete",
                global_step=self.global_steps,
                loss=loss_value,
                lr=self.get_lr()[0],
                loss_scale=self.loss_scale() if self.fp16_enabled() else None,
                throughput=self._calculate_throughput()
            )
```

### 3. Configuration

```json
{
    "logging": {
        "structured": true,
        "format": "json",
        "correlation_id": "training-run-001",
        "include_hostname": true,
        "log_level": "INFO"
    }
}
```

### 4. Backward Compatibility

Keep text logging as default, structured as opt-in:

```python
class LoggerFactory:
    @staticmethod
    def create_logger(name, structured=False, **kwargs):
        if structured:
            return StructuredLogger(name, **kwargs)
        else:
            return StandardLogger(name)  # Current behavior
```

### 5. Log Aggregation Examples

**Elasticsearch Query:**
```json
{
  "query": {
    "bool": {
      "must": [
        {"match": {"correlation_id": "train-abc123"}},
        {"match": {"event": "step_complete"}},
        {"range": {"data.global_step": {"gte": 1000}}}
      ]
    }
  }
}
```

**Datadog Dashboard:**
```
@event:step_complete @correlation_id:train-abc123 | stats avg(data.loss) by data.global_step
```

## Implementation Plan

### Phase 1: Core Logger (Week 1)
1. Implement StructuredLogger class
2. Add configuration support
3. Unit tests

### Phase 2: Engine Integration (Week 2)
1. Integrate with DeepSpeedEngine
2. Add key events (init, step, checkpoint)
3. Integration tests

### Milestones

| Week | Deliverable |
|------|-------------|
| 1 | StructuredLogger implementation |
| 2 | Engine integration and documentation |

**Total Effort:** 2 weeks

## Success Criteria

- [ ] Logs parseable by standard JSON tools
- [ ] Correlation ID traces across all ranks
- [ ] Integration guides for ELK, Datadog, CloudWatch
- [ ] No performance regression in logging path

## Backwards Compatibility

Fully backward compatible:
- Default remains text logging
- Structured logging is opt-in via config
- Existing log_dist() functions continue to work

## Alternatives Considered

### Alternative 1: Use OpenTelemetry

Full OpenTelemetry integration for logs, metrics, traces.

**Rejected because:** Too heavy for initial implementation. Can add later.

### Alternative 2: Structured only

Make structured logging the default.

**Rejected because:** Breaking change for existing users who parse text logs.

## Open Questions

1. **Should we include GPU metrics in every log?**
   - Pro: Rich debugging context
   - Con: Performance overhead
   - **Recommendation:** Optional via config

2. **What about log volume?**
   - **Recommendation:** Add log sampling for high-frequency events

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
