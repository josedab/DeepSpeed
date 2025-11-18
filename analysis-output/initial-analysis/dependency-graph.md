# DeepSpeed Dependency Analysis

**Commit SHA:** `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`
**Version:** 0.18.3

## Visual Dependency Map

```
┌─────────────────────────────────────────────────────────────────┐
│                        DeepSpeed 0.18.3                         │
└─────────────────────────────────────────────────────────────────┘
                               │
           ┌───────────────────┼───────────────────┐
           ▼                   ▼                   ▼
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │    Core     │    │   Runtime   │    │   Build     │
    │Dependencies │    │  Optional   │    │   System    │
    └─────────────┘    └─────────────┘    └─────────────┘
           │                   │                   │
    ┌──────┴──────┐     ┌──────┴──────┐     ┌──────┴──────┐
    │             │     │             │     │             │
    ▼             ▼     ▼             ▼     ▼             ▼
┌───────┐   ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐
│ torch │   │pydantic│ │triton │ │xgboost│ │ ninja │ │CUDA/  │
│       │   │≥2.0.0 │ │sparse │ │autotn │ │       │ │ROCm   │
└───────┘   └───────┘ └───────┘ └───────┘ └───────┘ └───────┘
    │                     │         │                   │
    ▼                     ▼         ▼                   ▼
┌───────┐           ┌───────┐ ┌───────┐           ┌───────┐
│numpy  │           │scipy  │ │sklearn│           │csrc/  │
│       │           │deepcmp│ │       │           │ops    │
└───────┘           └───────┘ └───────┘           └───────┘
```

## Dependency Categories

### Core Dependencies (Required)

| Package | Version | Purpose | License |
|---------|---------|---------|---------|
| **torch** | *unspecified* | ML framework | BSD |
| **numpy** | *unspecified* | Numerical ops | BSD |
| **pydantic** | ≥2.0.0 | Config validation | MIT |
| **packaging** | ≥20.0 | Version parsing | Apache-2.0 |
| **psutil** | - | System monitoring | BSD |
| **py-cpuinfo** | - | CPU information | MIT |
| **ninja** | - | Build system | Apache-2.0 |
| **msgpack** | - | Serialization | Apache-2.0 |
| **hjson** | - | JSON parsing | MIT |
| **einops** | - | Tensor operations | MIT |
| **tqdm** | - | Progress bars | MIT |

### Optional: AutoTuning

```
extras_require['autotuning']:
  - xgboost
```

| Package | Version | Purpose | Size |
|---------|---------|---------|------|
| xgboost | - | Gradient boosting | ~50 MB |

### Optional: Sparse Attention

```
extras_require['sparse_attn']:
  - triton==1.0.0
```

| Package | Version | Purpose | Notes |
|---------|---------|---------|-------|
| triton | ==1.0.0 | Compiler | **Conflicts with [triton]** |

### Optional: Triton Backend

```
extras_require['triton']:
  - triton==2.1.0
```

| Package | Version | Purpose | Notes |
|---------|---------|---------|-------|
| triton | ==2.1.0 | Compiler | **Conflicts with [sparse_attn]** |

### Optional: Inference

```
extras_require['inf']:
  - lm-eval
  - transformers
  - safetensors
```

| Package | Version | Purpose |
|---------|---------|---------|
| lm-eval | - | Model evaluation |
| transformers | - | HuggingFace models |
| safetensors | - | Safe serialization |

### Optional: Sparse Pruning

```
extras_require['sparse']:
  - neural-compressor==2.1.0
```

| Package | Version | Purpose |
|---------|---------|---------|
| neural-compressor | ==2.1.0 | Intel pruning |

### Optional: DeepCompile

```
extras_require['deepcompile']:
  - scipy
```

| Package | Version | Purpose |
|---------|---------|---------|
| scipy | - | Scientific computing |

### Optional: Stable Diffusion

```
extras_require['sd']:
  - diffusers
```

| Package | Version | Purpose |
|---------|---------|---------|
| diffusers | - | Diffusion models |

### Optional: 1-bit MPI

```
extras_require['1bit_mpi']:
  - mpi4py
```

| Package | Version | Purpose |
|---------|---------|---------|
| mpi4py | - | MPI bindings |

### Development Dependencies

| Package | Version | Purpose | Category |
|---------|---------|---------|----------|
| pytest | ≥5.0.0 | Testing | Testing |
| pytest-forked | - | Process isolation | Testing |
| pytest-xdist | - | Parallel tests | Testing |
| pytest-cov | - | Coverage | Testing |
| pytest-randomly | - | Random order | Testing |
| sphinx | - | Documentation | Docs |
| sphinx-rtd-theme | - | ReadTheDocs theme | Docs |
| recommonmark | - | Markdown support | Docs |
| docutils | <0.18 | RST processing | Docs |
| pre-commit | - | Git hooks | Quality |
| yapf | ==0.40.0 | Formatting | Quality |
| flake8 | ==5.0.4 | Linting | Quality |
| clang-format | ==0.8.0 | C++ format | Quality |
| transformers | ≥4.12.0 | Model testing | Testing |
| tensorboard | - | Visualization | Testing |
| wandb | - | Experiment tracking | Testing |
| accelerate | ≥0.24.1 | HF integration | Testing |

## Module Dependency Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    User Training Script                          │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              deepspeed.initialize()                              │
│              [deepspeed/__init__.py]                             │
└─────────────────────────────────────────────────────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
       ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
       │  Config     │  │   Engine    │  │ Comm Init   │
       │  Parsing    │  │   Setup     │  │             │
       └─────────────┘  └─────────────┘  └─────────────┘
              │                │                │
              ▼                ▼                ▼
       ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
       │DeepSpeed    │  │DeepSpeed   │  │torch.       │
       │Config       │  │Engine      │  │distributed  │
       │[config.py]  │  │[engine.py] │  │             │
       └─────────────┘  └─────────────┘  └─────────────┘
              │                │                │
              └────────────────┼────────────────┘
                               │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
             ┌──────────┐ ┌──────────┐ ┌──────────┐
             │ZeRO      │ │FP16/BF16 │ │Pipeline  │
             │Optimizer │ │Optimizer │ │Engine    │
             └──────────┘ └──────────┘ └──────────┘
                    │          │          │
                    └──────────┼──────────┘
                               │
                               ▼
             ┌─────────────────────────────────────┐
             │         Custom Ops (csrc/)          │
             │  Adam, LAMB, Transformer kernels    │
             └─────────────────────────────────────┘
```

## Internal Module Dependencies

### Engine Dependencies

```python
# engine.py imports:
from deepspeed.runtime.config import DeepSpeedConfig
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.comm import comm as dist
from deepspeed.monitor.monitor import MonitorMaster
from deepspeed.ops.adam import FusedAdam
```

### ZeRO Stage 3 Dependencies

```python
# stage3.py imports:
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
from deepspeed.runtime.swap_tensor import *
from deepspeed.comm import comm as dist
from deepspeed.accelerator import get_accelerator
```

### Communication Dependencies

```python
# comm.py imports:
import torch.distributed as torch_dist
from deepspeed.accelerator import get_accelerator
from deepspeed.comm.backend import Backend
from deepspeed.comm.torch import TorchBackend
```

## External Dependency Graph

```
DeepSpeed
├── torch (required)
│   ├── torch.distributed
│   ├── torch.cuda
│   └── torch.nn
├── pydantic (config validation)
├── ninja (build system)
│   └── compiles csrc/
└── optional features
    ├── triton (kernels)
    │   └── sparse attention
    ├── xgboost (autotuning)
    ├── scipy (deepcompile)
    ├── transformers (models)
    └── mpi4py (1-bit)
```

## Transitive Dependencies

### PyTorch Brings

```
torch
├── numpy
├── typing-extensions
├── sympy
├── networkx
├── jinja2
├── filelock
├── fsspec
├── nvidia-* (CUDA wheels)
└── triton (optional)
```

### Pydantic Brings

```
pydantic
├── typing-extensions
├── annotated-types
└── pydantic-core
```

### Transformers Brings

```
transformers
├── tokenizers
├── safetensors
├── huggingface-hub
├── regex
├── filelock
├── requests
├── tqdm
└── pyyaml
```

## Version Compatibility Matrix

### Python Versions

| Python | Support Status | Notes |
|--------|---------------|-------|
| 3.8 | Deprecated | EOL October 2024 |
| 3.9 | Supported | Tested in CI |
| 3.10 | Supported | Tested in CI |
| 3.11 | Supported | Tested in CI |
| 3.12 | Supported | Tested in CI |

### PyTorch Versions

| PyTorch | Support Status | Key Features |
|---------|---------------|--------------|
| 1.9+ | Minimum | Basic features |
| 2.0+ | Recommended | torch.compile support |
| 2.1+ | Recommended | Better BF16, InternLM |
| 2.3+ | Latest tested | Best performance |

### CUDA Versions

| CUDA | Support Status | GPU Architectures |
|------|---------------|-------------------|
| 10.x | Legacy | Pascal, Volta |
| 11.x | Supported | Ampere |
| 12.x | Recommended | Hopper, GH200 |

## Known Dependency Issues

### Critical Issues

1. **Missing torch version constraint**
   - `requirements.txt` has no version
   - Code requires torch≥2.0 features
   - **Risk**: Installation with old torch breaks

2. **Triton version conflict**
   - `sparse_attn` needs `triton==1.0.0`
   - `triton` extra needs `triton==2.1.0`
   - **Risk**: Cannot install both features

### Moderate Issues

3. **docutils<0.18 cap**
   - Blocks security updates
   - Required for Sphinx compatibility
   - **Risk**: Potential vulnerabilities

4. **Outdated pinned versions**
   - `lm-eval==0.3.0` (old)
   - `neural-compressor==2.1.0` (old)
   - **Risk**: Missing bug fixes

### Low Priority

5. **No dependency lock file**
   - Transitive versions unpinned
   - Non-reproducible builds

6. **Heavy optional dependencies**
   - xgboost adds 50MB
   - Consider lighter alternatives

## Recommendations

### Immediate Actions

```python
# requirements.txt changes
torch>=2.0.0,<3.0.0  # Add version bounds
numpy>=1.20.0        # Add minimum version
```

### CI/CD Additions

```yaml
# Add to workflow
- name: Security audit
  run: pip-audit
```

### Documentation

Create compatibility matrix:

```markdown
| DeepSpeed | PyTorch | CUDA | Python |
|-----------|---------|------|--------|
| 0.18.x | 2.0-2.4 | 11.8-12.x | 3.9-3.12 |
| 0.17.x | 1.13-2.3 | 11.7-12.x | 3.8-3.11 |
```

---

*Generated from commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
