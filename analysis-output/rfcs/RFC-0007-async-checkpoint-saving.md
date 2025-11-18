# RFC-0007: Asynchronous Checkpoint Saving

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Implement asynchronous checkpoint saving to eliminate training pipeline stalls during checkpoint operations.

## Motivation

Current checkpoint saving blocks training:

```python
# Current behavior
for step in range(total_steps):
    loss = engine(batch)
    engine.backward(loss)
    engine.step()

    if step % checkpoint_interval == 0:
        engine.save_checkpoint(save_dir)  # BLOCKS for 30-60 seconds
        # Training stalled, GPU idle
```

### Impact

- **30-60 seconds** per checkpoint for large models
- **Hourly checkpoints** = 4-8 minutes lost per hour (7-13%)
- **GPU idle time** = wasted compute budget
- **Memory pressure** during save

### Current Implementation Analysis

```python
# deepspeed/runtime/engine.py:2700-2900
def save_checkpoint(self, save_dir, tag=None, ...):
    # 1. Gather distributed state (communication)
    state_dict = self._get_state_dict()  # May require AllGather

    # 2. Serialize to CPU memory
    # 3. Write to disk (I/O bound)
    torch.save(state_dict, path)  # Blocking!

    # Training cannot proceed until complete
```

## Detailed Design

### Architecture

```python
class AsyncCheckpointManager:
    """Non-blocking checkpoint operations."""

    def __init__(self, engine):
        self.engine = engine
        self._pending_saves = []
        self._save_executor = ThreadPoolExecutor(max_workers=2)
        self._staging_buffer = None  # Double buffer for state

    def save_checkpoint_async(self, save_dir, tag=None, client_state=None):
        """Stage checkpoint and return immediately."""

        # 1. Fast: Copy state to staging buffer
        staged_state = self._stage_state(client_state)

        # 2. Submit background save
        future = self._save_executor.submit(
            self._background_save,
            save_dir, tag, staged_state
        )
        self._pending_saves.append(future)

        return future

    def _stage_state(self, client_state):
        """Fast copy of state to staging buffer."""
        # Use pinned memory for fast copy
        staged = {
            'module': self._fast_copy_state_dict(self.engine.module),
            'optimizer': self._fast_copy_optimizer_state(),
            'global_steps': self.engine.global_steps,
            'client_state': client_state
        }
        return staged

    def _background_save(self, save_dir, tag, state):
        """Run in background thread."""
        # I/O operations don't hold GIL
        path = os.path.join(save_dir, tag)
        os.makedirs(path, exist_ok=True)

        # Write checkpoint files
        torch.save(state['module'], f"{path}/model.pt")
        torch.save(state['optimizer'], f"{path}/optimizer.pt")
        # ...

        # Update metadata
        self._update_latest(save_dir, tag)

    def wait_for_checkpoints(self):
        """Wait for all pending saves to complete."""
        for future in self._pending_saves:
            future.result()
        self._pending_saves.clear()
```

### Double Buffering for State

```python
class StagingBuffer:
    """Pre-allocated buffer for fast state staging."""

    def __init__(self, size_bytes):
        # Allocate pinned memory
        self.buffer = torch.cuda.HostAllocator()(size_bytes)
        self._offset = 0

    def stage_tensor(self, tensor):
        """Copy tensor to staging buffer without blocking GPU."""
        size = tensor.numel() * tensor.element_size()

        # Async copy to pinned memory
        dest = self.buffer[self._offset:self._offset + size].view_as(tensor)
        dest.copy_(tensor, non_blocking=True)

        self._offset += size
        return dest

    def reset(self):
        self._offset = 0
```

### ZeRO-Aware Async Checkpoint

```python
class AsyncZeROCheckpoint:
    """Async checkpointing with ZeRO state handling."""

    def save_async(self, save_dir, tag):
        # ZeRO-3: Need to gather parameters
        if self.engine.zero_stage == 3:
            # Gather only what's needed (not full AllGather)
            return self._save_zero3_async(save_dir, tag)
        else:
            # Stages 1-2: Local state only
            return self._save_local_async(save_dir, tag)

    def _save_zero3_async(self, save_dir, tag):
        """Handle ZeRO-3 distributed state."""
        # Option 1: Each rank saves its partition
        # Option 2: Gather to rank 0 in background

        # We use Option 1 for speed
        local_state = self._get_local_partition()

        return self._save_executor.submit(
            self._background_save_partition,
            save_dir, tag, local_state, dist.get_rank()
        )
```

### Integration with Engine

```python
# deepspeed/runtime/engine.py

class DeepSpeedEngine:
    def __init__(self, ...):
        # ...
        self._async_checkpoint = AsyncCheckpointManager(self)

    def save_checkpoint(self, save_dir, tag=None, client_state=None,
                        async_save=False):
        """Save checkpoint, optionally async."""
        if async_save:
            return self._async_checkpoint.save_checkpoint_async(
                save_dir, tag, client_state
            )
        else:
            # Original synchronous behavior
            return self._save_checkpoint_sync(save_dir, tag, client_state)

    def wait_for_checkpoint(self):
        """Wait for pending async checkpoints."""
        self._async_checkpoint.wait_for_checkpoints()
```

### Configuration

```json
{
    "checkpoint": {
        "async_save": true,
        "staging_buffer_size": "2GB",
        "max_pending_checkpoints": 2,
        "save_on_sigterm": true
    }
}
```

## Example Usage

### Basic Async Checkpoint

```python
for step in range(total_steps):
    loss = engine(batch)
    engine.backward(loss)
    engine.step()

    if step % checkpoint_interval == 0:
        # Non-blocking! Returns immediately
        future = engine.save_checkpoint(save_dir, async_save=True)

# Wait for final checkpoint before exit
engine.wait_for_checkpoint()
```

### With Progress Callback

```python
def on_checkpoint_complete(future):
    result = future.result()
    logger.info(f"Checkpoint saved: {result['path']}")

future = engine.save_checkpoint(save_dir, async_save=True)
future.add_done_callback(on_checkpoint_complete)
```

## Implementation Plan

### Phase 1: Core Infrastructure (Weeks 1-2)
1. Implement AsyncCheckpointManager
2. Add staging buffer with pinned memory
3. Background thread pool

### Phase 2: ZeRO Integration (Weeks 3-4)
1. Handle ZeRO-1/2 local state
2. Handle ZeRO-3 partitioned state
3. Test distributed scenarios

### Phase 3: Polish and Testing (Weeks 5-6)
1. Error handling and recovery
2. Performance optimization
3. Documentation

### Milestones

| Week | Deliverable |
|------|-------------|
| 2 | Basic async save working |
| 4 | ZeRO stages 1-3 supported |
| 6 | Production ready with docs |

**Total Effort:** 6 weeks (1 developer)

## Success Criteria

- [ ] <5% throughput impact from checkpointing (vs current 7-13%)
- [ ] Works with all ZeRO stages
- [ ] No data corruption in async saves
- [ ] Graceful handling of rapid checkpoint requests
- [ ] Proper cleanup on failures

## Backwards Compatibility

Fully backward compatible:
- Default `async_save=False` preserves current behavior
- New parameter enables async mode
- Existing checkpoint format unchanged

## Alternatives Considered

### Alternative 1: Separate Checkpoint Process

Fork a process for checkpoint saving.

**Rejected because:**
- High memory overhead (copy all state)
- Complex IPC for state transfer

### Alternative 2: Incremental Checkpoints

Save only changed parameters.

**Rejected because:**
- Complex change tracking
- Doesn't address I/O blocking

### Alternative 3: Remote Checkpoint Storage

Stream directly to cloud storage.

**Can be combined:** Async local then async upload to cloud.

## Open Questions

1. **Memory overhead for staging buffer?**
   - **Recommendation:** Size automatically based on model

2. **What if save fails in background?**
   - **Recommendation:** Retry once, then surface error on next save call

3. **How many pending checkpoints allowed?**
   - **Recommendation:** 2 max, block if exceeded

## Risks

1. **Memory pressure** from double buffering
   - **Mitigation:** Auto-size buffer, fall back to sync

2. **Data inconsistency** if training continues
   - **Mitigation:** State copied atomically to staging

3. **Lost checkpoints** on crash during async
   - **Mitigation:** Sync save on SIGTERM

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
