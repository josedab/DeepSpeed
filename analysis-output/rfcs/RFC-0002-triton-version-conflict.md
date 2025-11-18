# RFC-0002: Resolve Triton Version Conflict

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Resolve the conflicting triton version requirements between `sparse_attn` (triton==1.0.0) and `triton` (triton==2.1.0) extras to allow users to install both features simultaneously.

## Motivation

Currently, users cannot install both sparse attention and triton features:

```bash
# This fails
pip install deepspeed[sparse_attn,triton]
# ERROR: Cannot install triton==1.0.0 and triton==2.1.0
```

### Current Configuration

```python
# setup.py extras_require
'sparse_attn': ['triton==1.0.0'],
'triton': ['triton==2.1.0'],
```

### Impact

- Users must choose between features
- Confusing installation experience
- May prevent adoption of sparse attention

## Detailed Design

### Option A: Upgrade sparse_attn to triton 2.x (Recommended)

Update sparse attention to work with triton 2.x:

```python
# setup.py
extras_require = {
    'sparse_attn': ['triton>=2.0.0'],
    'triton': ['triton>=2.0.0'],
}
```

**Required Changes:**
1. Update sparse attention kernels for triton 2.x API
2. Test performance parity
3. Update documentation

### Option B: Version Range

Allow flexible versions:

```python
extras_require = {
    'sparse_attn': ['triton>=1.0.0,<3.0.0'],
    'triton': ['triton>=2.0.0,<3.0.0'],
}
```

**Risk:** May have incompatibilities at runtime.

### Option C: Separate Packages

Create separate extras that don't conflict:

```python
extras_require = {
    'sparse_attn_v1': ['triton==1.0.0'],
    'sparse_attn': ['triton>=2.0.0'],  # New default
    'triton': ['triton>=2.0.0'],
}
```

## Implementation Plan

### Phase 1: Assessment (Day 1)
1. Inventory triton API usage in sparse attention
2. Identify breaking changes between 1.x and 2.x
3. Estimate migration effort

### Phase 2: Migration (Days 2-3)
1. Update sparse attention kernels for triton 2.x
2. Run performance benchmarks
3. Update tests

### Phase 3: Release (Day 3)
1. Update setup.py
2. Update documentation
3. Add deprecation notice for triton 1.x

**Total Effort:** 3 days

## Success Criteria

- [ ] `pip install deepspeed[sparse_attn,triton]` succeeds
- [ ] Sparse attention performance within 5% of triton 1.x
- [ ] All existing tests pass

## Backwards Compatibility

Users relying on triton 1.x behavior may need to update their code. Provide migration guide in release notes.

## Alternatives Considered

### Remove sparse_attn triton dependency

Make triton optional for sparse attention, with fallback to pure PyTorch.

**Rejected because:** Would significantly reduce performance.

### Pin both to same version

```python
'sparse_attn': ['triton==2.1.0'],
'triton': ['triton==2.1.0'],
```

**This is Option A** - the recommended approach.

## Open Questions

1. **What's the performance difference between triton 1.x and 2.x for sparse attention?**
   - Need to benchmark before deciding

2. **Are there users dependent on triton 1.x API?**
   - Check GitHub issues and discussions

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
