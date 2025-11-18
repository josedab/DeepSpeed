# RFC-0004: Improve Configuration Error Messages

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Enhance DeepSpeed configuration error messages to be actionable—showing what's wrong, why it matters, and how to fix it.

## Motivation

Current configuration errors in DeepSpeed are often cryptic:

```python
# Current error
DeepSpeedConfigError: Invalid configuration value

# What users need
DeepSpeedConfigError:
  Invalid ZeRO stage: 5

  Valid values: 0, 1, 2, 3

  Stage 0: Standard data parallelism
  Stage 1: Optimizer state partitioning (4x memory reduction)
  Stage 2: + Gradient partitioning (8x memory reduction)
  Stage 3: + Parameter partitioning (linear scaling)

  See: https://www.deepspeed.ai/docs/config-json/#zero-optimization
```

### Problems

1. **No context:** Errors don't explain what went wrong
2. **No guidance:** No suggestions for valid values
3. **No documentation links:** Users must search for answers
4. **No common fixes:** Known issues not mentioned

### Impact

- Increased support burden (config errors are top GitHub issues)
- Slower onboarding for new users
- Frustration leading to user churn

## Detailed Design

### 1. Error Message Structure

Define a standard format for all configuration errors:

```python
class ConfigError:
    def __init__(
        self,
        message: str,
        parameter: str,
        actual_value: Any,
        valid_values: Optional[List] = None,
        suggestion: Optional[str] = None,
        docs_link: Optional[str] = None,
        related_params: Optional[List[str]] = None
    ):
        self.message = message
        # ... store all fields

    def __str__(self):
        lines = [
            f"Configuration Error: {self.message}",
            f"",
            f"Parameter: {self.parameter}",
            f"Value: {self.actual_value}",
        ]

        if self.valid_values:
            lines.append(f"Valid values: {', '.join(map(str, self.valid_values))}")

        if self.suggestion:
            lines.append(f"")
            lines.append(f"Suggestion: {self.suggestion}")

        if self.docs_link:
            lines.append(f"")
            lines.append(f"Documentation: {self.docs_link}")

        return "\n".join(lines)
```

### 2. Validation with Rich Errors

Update validators in `config.py`:

```python
# deepspeed/runtime/config.py

class ZeroConfig(DeepSpeedConfigModel):
    stage: int = 0

    @validator('stage')
    def validate_stage(cls, v):
        if v not in [0, 1, 2, 3]:
            raise ConfigError(
                message=f"Invalid ZeRO stage: {v}",
                parameter="zero_optimization.stage",
                actual_value=v,
                valid_values=[0, 1, 2, 3],
                suggestion="Start with stage 2 for most use cases",
                docs_link="https://www.deepspeed.ai/docs/config-json/#zero-optimization"
            )
        return v
```

### 3. Common Error Patterns

#### Batch Size Errors

```python
def _validate_batch_size(self):
    if self.train_batch_size % self.dp_world_size != 0:
        actual_gas = self.train_batch_size / (self.micro_batch * self.dp_world_size)
        suggested_batch = self.micro_batch * self.dp_world_size * round(actual_gas)

        raise ConfigError(
            message="train_batch_size must be divisible by (micro_batch_size * world_size)",
            parameter="train_batch_size",
            actual_value=self.train_batch_size,
            suggestion=f"Try train_batch_size={suggested_batch}",
            related_params=[
                "train_micro_batch_size_per_gpu",
                "gradient_accumulation_steps"
            ],
            calculation=f"""
  train_batch_size = micro_batch * world_size * gradient_accumulation
  {self.train_batch_size} ≠ {self.micro_batch} * {self.dp_world_size} * {actual_gas:.1f}

  Either:
  - Set train_batch_size to {suggested_batch}
  - Set gradient_accumulation_steps to {round(actual_gas)}
            """
        )
```

#### FP16/BF16 Conflicts

```python
if self.fp16_enabled and self.bf16_enabled:
    raise ConfigError(
        message="Cannot enable both FP16 and BF16",
        parameter="fp16.enabled / bf16.enabled",
        actual_value="both true",
        suggestion="Choose one precision mode. BF16 recommended for transformers.",
        docs_link="https://www.deepspeed.ai/docs/config-json/#fp16-training-options"
    )
```

### 4. Configuration Linter

Add a standalone linter for catching issues before training:

```python
# deepspeed/utils/config_linter.py

class ConfigLinter:
    def __init__(self, config: dict):
        self.config = config
        self.warnings = []
        self.errors = []

    def lint(self) -> Tuple[List[str], List[str]]:
        self._check_deprecated_params()
        self._check_conflicting_params()
        self._check_suboptimal_settings()
        return self.errors, self.warnings

    def _check_deprecated_params(self):
        deprecated = {
            "fp16.hysteresis": "Use loss_scale_window instead",
            "zero_optimization.allgather_partitions": "Removed in 0.15.0"
        }
        for param, message in deprecated.items():
            if self._get_nested(param) is not None:
                self.warnings.append(f"Deprecated: {param} - {message}")

    def _check_suboptimal_settings(self):
        # Check for common performance issues
        if self.config.get('zero_optimization', {}).get('stage') == 3:
            if not self.config.get('zero_optimization', {}).get('overlap_comm', False):
                self.warnings.append(
                    "ZeRO-3 without overlap_comm may be slow. "
                    "Consider: zero_optimization.overlap_comm = true"
                )
```

Usage:

```bash
deepspeed --config-lint ds_config.json
```

### 5. Interactive Configuration Helper

```python
# deepspeed/utils/config_helper.py

def suggest_config(model_params: int, num_gpus: int, gpu_memory_gb: float) -> dict:
    """Suggest optimal configuration based on hardware and model."""

    memory_per_gpu = estimate_memory_per_gpu(model_params, num_gpus)

    if memory_per_gpu < gpu_memory_gb * 0.5:
        stage = 1
        suggestion = "Model fits easily, Stage 1 minimizes communication"
    elif memory_per_gpu < gpu_memory_gb * 0.8:
        stage = 2
        suggestion = "Comfortable fit with Stage 2"
    elif memory_per_gpu < gpu_memory_gb:
        stage = 3
        suggestion = "Tight fit, Stage 3 recommended"
    else:
        stage = 3
        offload = True
        suggestion = "Model too large, Stage 3 with offloading required"

    return {
        "zero_optimization": {
            "stage": stage,
            "overlap_comm": stage >= 2
        },
        "_suggestion": suggestion
    }
```

## Example Usage

### Before (Current)

```python
>>> engine, _, _, _ = deepspeed.initialize(model=model, config=config)
ValueError: train_batch_size must be divisible by ...
```

### After (Proposed)

```python
>>> engine, _, _, _ = deepspeed.initialize(model=model, config=config)
DeepSpeedConfigError:

  Batch size configuration error

  Parameter: train_batch_size
  Current value: 100

  train_batch_size must equal:
    micro_batch_size × world_size × gradient_accumulation_steps

  Your configuration:
    train_batch_size: 100
    micro_batch_size: 8
    world_size: 4
    gradient_accumulation_steps: ?

  This gives: 8 × 4 × ? = 100, which requires GAS = 3.125 (not integer)

  Suggestions:
    - Set train_batch_size to 96 (for GAS = 3)
    - Set train_batch_size to 128 (for GAS = 4)

  Documentation:
    https://www.deepspeed.ai/docs/config-json/#batch-size-related-parameters
```

## Implementation Plan

### Phase 1: Error Framework (Week 1)
1. Implement `ConfigError` class
2. Update top 10 most common error messages
3. Add documentation links

### Phase 2: Validation Enhancement (Week 2)
1. Add rich errors to all validators
2. Implement suggestion logic
3. Add related parameter hints

### Phase 3: Tools (Week 3)
1. Implement config linter
2. Create config helper
3. Add CLI integration

### Milestones

| Week | Deliverable |
|------|-------------|
| 1 | ConfigError class and top 10 errors improved |
| 2 | All validators updated with rich errors |
| 3 | Linter and helper tools |

**Total Effort:** 2-3 weeks (1 developer)

## Backwards Compatibility

No breaking changes. Error messages are enhanced but errors still raised for same invalid configurations.

## Alternatives Considered

### Alternative 1: Schema-Based Validation Only

Use JSON Schema for validation with standard error messages.

**Rejected because:** JSON Schema errors are generic, can't provide DeepSpeed-specific suggestions.

### Alternative 2: Web-Based Config Editor

Build web UI for configuration with validation.

**Rejected because:** High effort, users prefer text editors and version control.

## Open Questions

1. **Should we auto-fix obvious errors?**
   - Pro: Better UX
   - Con: Surprising behavior
   - **Recommendation:** Show fix but require user confirmation

2. **How verbose should errors be?**
   - **Recommendation:** Full detail by default, add `--terse` flag for CI

## Success Criteria

- [ ] 50% reduction in config-related GitHub issues
- [ ] All error messages include valid values and suggestions
- [ ] Config linter catches common mistakes before training
- [ ] User satisfaction increase in surveys

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
