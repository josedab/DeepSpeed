# RFC-0001: Add Torch Version Constraints

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Add explicit PyTorch version constraints to `requirements.txt` to prevent installation failures and ensure compatibility with DeepSpeed features.

## Motivation

Currently, `requirements.txt` lists `torch` without any version specification:

```
# requirements/requirements.txt
torch
```

This causes several problems:

1. **Silent Incompatibility:** Users may install old torch versions that don't support DeepSpeed features
2. **Confusing Errors:** Feature-specific errors appear at runtime instead of installation time
3. **No Guidance:** Users don't know which torch versions are tested/supported

The codebase uses features from torch 2.0+ (torch.compile integration), torch 2.1+ (BF16 improvements), and torch 2.3+ (latest optimizations). Without version constraints, users encounter cryptic errors.

### Example Failure

```python
# User installs with old torch
pip install deepspeed  # Gets torch 1.8

# Later, when using DeepCompile
from deepspeed.compile import enable_compile
# ImportError: cannot import name 'compile' from 'torch'
```

## Detailed Design

### 1. Update requirements.txt

```python
# requirements/requirements.txt
torch>=2.0.0,<3.0.0
numpy>=1.20.0
```

### 2. Update setup.py to Validate

```python
# setup.py
def check_torch_version():
    try:
        import torch
        from packaging import version
        if version.parse(torch.__version__) < version.parse("2.0.0"):
            print(f"WARNING: DeepSpeed requires torch>=2.0.0, found {torch.__version__}")
            print("Some features may not work correctly.")
    except ImportError:
        pass  # Will be caught by pip install

check_torch_version()
```

### 3. Document Version Requirements

Add to README.md:

```markdown
## Requirements

- **PyTorch:** 2.0.0 or higher (2.3+ recommended for best performance)
- **Python:** 3.9 or higher (3.8 EOL October 2024)
- **CUDA:** 11.8 or higher (12.x recommended)

### Version Compatibility Matrix

| DeepSpeed | PyTorch | Python | CUDA |
|-----------|---------|--------|------|
| 0.18.x | 2.0-2.4 | 3.9-3.12 | 11.8-12.x |
| 0.17.x | 1.13-2.3 | 3.8-3.11 | 11.7-12.x |
```

### 4. Add CI Validation

```yaml
# .github/workflows/check-deps.yml
name: Validate Dependencies
on: [push, pull_request]
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Check version constraints
        run: |
          # Verify torch has version constraint
          grep -E "torch[>=<]" requirements/requirements.txt || exit 1
          echo "Version constraints present"
```

## Example Usage

### Before (Current)

```bash
pip install deepspeed
# Installs whatever torch version pip decides
# May get torch 1.8 on some systems
```

### After (Proposed)

```bash
pip install deepspeed
# pip error: torch>=2.0.0 required but 1.8.0 found
# Clear error message tells user what to do
```

## Implementation Plan

### Phase 1: Add Constraints (Day 1)
1. Update `requirements/requirements.txt`
2. Update `setup.py` with warning check
3. Add CI validation

### Phase 2: Documentation (Day 2)
1. Update README with version requirements
2. Create compatibility matrix
3. Update installation docs

### Milestones

| Day | Deliverable |
|-----|-------------|
| 1 | Version constraints in requirements |
| 1 | CI validation workflow |
| 2 | Documentation updates |
| 2 | PR submitted for review |

**Total Effort:** 2 developer-days

## Backwards Compatibility

### Breaking Change

Users with torch <2.0.0 will get installation errors. This is intentional—running with old torch causes subtle bugs that are harder to debug.

### Migration Path

Users must upgrade torch before installing DeepSpeed:

```bash
pip install --upgrade torch
pip install deepspeed
```

### Deprecation Notice

Add notice in release notes:

```markdown
## Breaking Changes

- DeepSpeed now requires PyTorch 2.0.0 or higher
- Users on older PyTorch versions should use DeepSpeed 0.17.x
```

## Alternatives Considered

### Alternative 1: No Constraint, Better Error Messages

Add runtime checks with helpful errors:

```python
# deepspeed/__init__.py
if version.parse(torch.__version__) < version.parse("2.0.0"):
    raise ImportError(
        f"DeepSpeed requires torch>=2.0.0, found {torch.__version__}. "
        "Please upgrade: pip install --upgrade torch"
    )
```

**Rejected because:** User has already installed DeepSpeed, may have conflicts.

### Alternative 2: Soft Constraint with Warnings

```
torch>=1.9.0
```

With runtime warnings for missing features.

**Rejected because:** Torch 1.9 lacks many features DeepSpeed uses. Better to require working version.

### Alternative 3: Multiple Requirements Files

```
requirements-torch1.txt   # torch>=1.9,<2.0
requirements-torch2.txt   # torch>=2.0,<3.0
```

**Rejected because:** Complex for users, hard to maintain.

## Open Questions

1. **Should we cap torch version?**
   - Pro: Prevents untested versions
   - Con: Blocks users from latest torch
   - **Recommendation:** Cap at <3.0.0 for now

2. **What about torch-nightly users?**
   - **Recommendation:** Document that nightly is unsupported but may work

3. **How to handle ROCm PyTorch?**
   - **Recommendation:** Same version constraints apply, ROCm wheels use same versioning

## Success Criteria

- [ ] Zero GitHub issues about torch version incompatibility
- [ ] Installation fails clearly if torch<2.0.0
- [ ] Compatibility matrix visible in README
- [ ] CI validates version constraints exist

## Rollback Strategy

If this causes issues:

1. Relax constraint to `torch>=1.9.0`
2. Add runtime warnings instead of hard requirement
3. Revert PR and investigate specific failures

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
