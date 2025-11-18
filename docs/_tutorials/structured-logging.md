---
title: "Structured Logging"
excerpt: "JSON-formatted logging for better debugging, monitoring, and log aggregation in distributed training"
tags: monitoring debugging logging
---

# Structured Logging

DeepSpeed provides structured (JSON) logging capabilities to enable better debugging, monitoring, and log aggregation in distributed training environments.

## Overview

Traditional text-based logging is hard to query and analyze at scale. Structured logging outputs JSON-formatted entries that are easily parseable by log aggregation systems like Elasticsearch, Datadog, and CloudWatch.

### Traditional Log Output
```
[2024-01-15 10:30:45] [INFO] [engine.py:234:step] Completed step 1000
[2024-01-15 10:30:45] [INFO] [engine.py:235:step] Loss: 2.345
```

### Structured Log Output
```json
{
  "timestamp": "2024-01-15T10:30:45.123Z",
  "level": "INFO",
  "component": "deepspeed.engine",
  "event": "step_complete",
  "correlation_id": "train-abc123",
  "rank": 0,
  "world_size": 8,
  "data": {
    "global_step": 1000,
    "lr": 0.0001,
    "loss_scale": 4096.0
  }
}
```

## Benefits

1. **Easy querying**: Filter logs by step, rank, component, or any field
2. **Correlation tracking**: Trace operations across all ranks using correlation IDs
3. **Log aggregation**: Direct integration with ELK, Datadog, CloudWatch
4. **Rich context**: Structured metadata for debugging

## Configuration

Enable structured logging in your DeepSpeed configuration:

```json
{
  "logging": {
    "structured": true,
    "correlation_id": "training-run-001",
    "include_hostname": true,
    "log_level": "INFO",
    "log_sampling": {
      "enabled": false,
      "rate": 1.0
    }
  }
}
```

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `structured` | bool | `false` | Enable structured JSON logging |
| `correlation_id` | string | auto-generated | Unique ID for tracing across ranks |
| `include_hostname` | bool | `false` | Include hostname in log entries |
| `log_level` | string | `"INFO"` | Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL) |
| `log_sampling.enabled` | bool | `false` | Enable log sampling for high-frequency events |
| `log_sampling.rate` | float | `1.0` | Sampling rate (0.0 to 1.0) |

## Events

When enabled, DeepSpeed automatically logs the following events:

### Engine Events

| Event | Description | Data Fields |
|-------|-------------|-------------|
| `engine_init` | Engine initialization complete | `zero_stage`, `train_batch_size`, `optimizer_name`, etc. |
| `step_complete` | Training step complete | `global_step`, `global_samples`, `lr`, `loss_scale`, `grad_norm` |
| `checkpoint_saved` | Checkpoint saved | `save_dir`, `tag`, `global_step` |
| `checkpoint_loaded` | Checkpoint loaded | `load_dir`, `tag`, `load_path`, `global_step` |

## Log Aggregation Integration

### Elasticsearch Query Example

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

### Datadog Dashboard

```
@event:step_complete @correlation_id:train-abc123 | stats avg(data.lr) by data.global_step
```

### CloudWatch Insights

```sql
fields @timestamp, data.global_step, data.lr, data.loss_scale
| filter event = 'step_complete'
| filter correlation_id = 'train-abc123'
| sort @timestamp desc
| limit 100
```

## Using the StructuredLogger API

For custom logging in your training code:

```python
from deepspeed.utils import create_structured_logger

# Create a logger
logger = create_structured_logger(
    name="my.training.component",
    correlation_id="my-training-run"
)

# Log events with structured data
logger.info(
    "batch_processed",
    batch_idx=100,
    loss=2.345,
    accuracy=0.89
)

# Create a child logger with additional context
epoch_logger = logger.with_context(epoch=5)
epoch_logger.info("epoch_start", total_batches=1000)
```

### One-off Structured Logging

For quick structured logging without creating a logger:

```python
from deepspeed.utils import log_structured

log_structured(
    "custom_event",
    component="data_loader",
    batch_size=32,
    num_workers=4
)
```

### Logging with Rank Filtering

Control which ranks produce log output:

```python
# Only log from rank 0
logger.info("training_started", ranks=[0])

# Log from all ranks
logger.info("barrier_reached", ranks=[-1])

# Log from specific ranks
logger.info("gradient_computed", ranks=[0, 1, 2, 3])
```

## Backward Compatibility

Structured logging is fully backward compatible:

- **Default remains text logging**: Structured logging is opt-in via configuration
- **Existing `log_dist()` functions continue to work**: No changes required for existing code
- **Gradual migration**: Enable structured logging in new projects, keep text in existing ones

## Example: Complete Training Setup

```python
import deepspeed
import torch

# Model and data setup
model = MyModel()
training_data = get_training_data()

# DeepSpeed config with structured logging
config = {
    "train_batch_size": 32,
    "optimizer": {
        "type": "Adam",
        "params": {"lr": 1e-4}
    },
    "logging": {
        "structured": true,
        "correlation_id": "experiment-001",
        "include_hostname": true
    }
}

# Initialize DeepSpeed
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=config,
    training_data=training_data
)

# Training loop - structured logs are automatically generated
for step, batch in enumerate(training_data):
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()

    # Automatic structured logging for:
    # - step_complete (with global_step, lr, loss_scale, etc.)

# Save checkpoint - automatic structured logging
model_engine.save_checkpoint("./checkpoints", tag="final")
```

## Performance Considerations

1. **Log sampling**: For high-frequency events, enable sampling to reduce overhead
2. **Log level**: Use appropriate log levels (INFO for important events, DEBUG for verbose)
3. **Hostname**: Only enable `include_hostname` if needed for debugging

## Troubleshooting

### Logs not appearing
- Verify `structured: true` is set in config
- Check log level is appropriate for the events
- Ensure rank filtering allows output

### Parsing errors
- Validate JSON syntax in log output
- Check for special characters in string fields
- Use the `default=str` serializer for non-standard types

### Performance issues
- Enable log sampling for high-frequency events
- Reduce log level to WARNING or ERROR
- Disable hostname lookup if not needed

## Related Documentation

- [Monitoring Guide](monitor.md)
- [Communication Logging](comms-logging.md)
- [Flops Profiler](flops-profiler.md)
