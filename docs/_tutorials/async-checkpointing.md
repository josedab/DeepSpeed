---
title: "Asynchronous Checkpoint Saving"
tags: checkpointing performance
---

# Asynchronous Checkpoint Saving

DeepSpeed supports asynchronous checkpoint saving to eliminate training pipeline stalls during checkpoint operations. This feature allows training to continue while checkpoints are being saved in the background.

## Overview

Traditional synchronous checkpoint saving blocks training for 30-60 seconds for large models. With hourly checkpoints, this can result in 7-13% GPU idle time. Asynchronous checkpoint saving addresses this by:

1. Quickly staging checkpoint state to CPU memory
2. Saving checkpoints in background threads
3. Allowing training to continue immediately

## Configuration

Enable async checkpoint saving in your DeepSpeed configuration:

```json
{
    "train_batch_size": 32,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 0.001
        }
    },
    "checkpoint": {
        "async_save": true,
        "staging_buffer_size": "2GB",
        "max_pending_checkpoints": 2,
        "save_on_sigterm": true
    }
}
```

### Configuration Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `async_save` | Enable asynchronous checkpoint saving | `false` |
| `staging_buffer_size` | Size of staging buffer for state (supports "GB", "MB" suffixes) | `"2GB"` |
| `max_pending_checkpoints` | Maximum number of pending checkpoint saves | `2` |
| `save_on_sigterm` | Complete pending saves on SIGTERM | `true` |

## Usage

### Basic Usage

When async checkpoint saving is enabled via configuration, checkpoints are saved asynchronously by default:

```python
for step in range(total_steps):
    loss = engine(batch)
    engine.backward(loss)
    engine.step()

    if step % checkpoint_interval == 0:
        # Returns immediately! Checkpoint saved in background
        engine.save_checkpoint(save_dir)

# Wait for all checkpoints before exit
engine.wait_for_checkpoint()
```

### Explicit Async Save

You can explicitly request async or sync saves regardless of configuration:

```python
# Force async save
future = engine.save_checkpoint(save_dir, async_save=True)

# Force sync save
engine.save_checkpoint(save_dir, async_save=False)
```

### Checking Pending Checkpoints

```python
# Check if there are pending saves
if engine.has_pending_checkpoints():
    print(f"Pending checkpoints: {engine.get_pending_checkpoint_count()}")

# Wait for all pending saves with timeout
engine.wait_for_checkpoint(timeout=60)  # 60 second timeout
```

### With Progress Callbacks

When using explicit async saves, you can track completion:

```python
def on_checkpoint_complete(future):
    try:
        result = future.result()
        print(f"Checkpoint saved: {result['path']}")
    except Exception as e:
        print(f"Checkpoint failed: {e}")

future = engine.save_checkpoint(save_dir, async_save=True)
future.add_done_callback(on_checkpoint_complete)
```

## How It Works

### Architecture

The async checkpoint system uses three main components:

1. **StagingBuffer**: Pre-allocated CPU memory buffer for fast state staging
2. **AsyncCheckpointManager**: Manages background save operations using a thread pool
3. **AsyncZeROCheckpoint**: Handles ZeRO-aware checkpointing with partition support

### State Staging

When saving a checkpoint:

1. Model and optimizer state is quickly copied to CPU staging buffer
2. A background thread takes ownership of the staged state
3. Training continues immediately
4. Background thread writes state to disk

This approach works well because:
- GPU-to-CPU copies can be non-blocking
- Disk I/O operations release Python's GIL
- Thread pool limits memory overhead

### ZeRO Support

The async checkpoint system supports all ZeRO stages:

- **ZeRO Stage 0-2**: Each rank saves its local optimizer state
- **ZeRO Stage 3**: Each rank saves its parameter partition

## Best Practices

### Memory Considerations

The staging buffer doubles memory overhead temporarily. Configure `staging_buffer_size` based on your model size:

```json
{
    "checkpoint": {
        "async_save": true,
        "staging_buffer_size": "1GB"  // Adjust based on model size
    }
}
```

### Pending Checkpoint Limits

The `max_pending_checkpoints` parameter prevents unbounded memory growth. When the limit is reached, the next save will block until a pending save completes:

```json
{
    "checkpoint": {
        "async_save": true,
        "max_pending_checkpoints": 2  // Block if 2 saves pending
    }
}
```

### Graceful Shutdown

Always call `wait_for_checkpoint()` before exit to ensure all checkpoints are saved:

```python
try:
    # Training loop
    for epoch in range(num_epochs):
        train_epoch()
        engine.save_checkpoint(save_dir)
finally:
    # Ensure checkpoints complete
    engine.wait_for_checkpoint()
```

The `save_on_sigterm` option automatically handles SIGTERM signals by completing pending saves before exit.

### Error Handling

If a background save fails, the error is surfaced on the next save call:

```python
try:
    engine.save_checkpoint(save_dir)
except RuntimeError as e:
    print(f"Previous async checkpoint failed: {e}")
    # Retry or handle error
```

## Performance Impact

Expected improvements with async checkpoint saving:

| Metric | Synchronous | Asynchronous |
|--------|-------------|--------------|
| Checkpoint overhead | 7-13% | <5% |
| GPU idle time | 30-60s per save | ~0s |
| Memory overhead | 1x | ~2x (temporary) |

## Backwards Compatibility

The async checkpoint feature is fully backwards compatible:

- Default `async_save=false` preserves existing behavior
- Checkpoint file format is unchanged
- Existing checkpoints can be loaded normally

## Limitations

- Memory overhead from staging buffer
- Not recommended for extremely memory-constrained systems
- Some overhead from state copying to staging buffer

## Comparison with Decoupled Checkpointing

DeepSpeed offers two async checkpoint approaches:

| Feature | Async Checkpoint | Decoupled Checkpoint |
|---------|------------------|---------------------|
| Implementation | Thread pool | Separate process |
| Memory overhead | Moderate | Higher (full copy) |
| Configuration | `async_save: true` | `writer.decoupled: true` |
| State sharing | Direct memory access | IPC queue |

Choose async checkpoint for simpler setup and lower memory overhead. Use decoupled checkpoint for complete isolation of checkpoint I/O.

## Troubleshooting

### High Memory Usage

If memory usage is too high, reduce the staging buffer size:

```json
{
    "checkpoint": {
        "staging_buffer_size": "512MB"
    }
}
```

### Checkpoints Not Completing

Ensure `wait_for_checkpoint()` is called before exit:

```python
# Always wait before exit
engine.wait_for_checkpoint()
```

### Errors After Async Save

Check for errors from previous saves:

```python
# Errors from background saves surface on next save
try:
    engine.save_checkpoint(save_dir)
except RuntimeError as e:
    logger.error(f"Checkpoint error: {e}")
```

## API Reference

### DeepSpeedEngine Methods

#### `save_checkpoint(save_dir, tag=None, client_state={}, save_latest=True, exclude_frozen_parameters=False, async_save=None)`

Save a training checkpoint.

**Parameters:**
- `save_dir`: Directory for saving the checkpoint
- `tag`: Checkpoint identifier (default: global_step)
- `client_state`: User state dictionary to include
- `save_latest`: Create 'latest' pointer file
- `exclude_frozen_parameters`: Exclude frozen params
- `async_save`: Force async/sync save (None uses config)

**Returns:**
- `True` for sync saves
- `Future` object for async saves

#### `wait_for_checkpoint(timeout=None)`

Wait for pending async checkpoints to complete.

**Parameters:**
- `timeout`: Maximum wait time in seconds

**Returns:**
- `True` when all checkpoints complete

#### `has_pending_checkpoints()`

Check if there are pending checkpoint saves.

**Returns:**
- `bool`: True if checkpoints are pending

#### `get_pending_checkpoint_count()`

Get number of pending checkpoint saves.

**Returns:**
- `int`: Number of pending checkpoints
