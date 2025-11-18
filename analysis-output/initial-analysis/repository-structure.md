# DeepSpeed Repository Structure

**Commit SHA:** `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Root Directory Overview

```
DeepSpeed/
├── deepspeed/           # Main Python package (25 subdirectories)
├── csrc/                # C++/CUDA kernel source (20 subdirectories)
├── op_builder/          # Operation builder framework
├── accelerator/         # Hardware abstraction layer
├── tests/               # Test suite (12+ categories)
├── docs/                # Documentation
├── examples/            # Usage examples
├── blogs/               # Technical blog posts
├── requirements/        # Dependency specifications
├── docker/              # Container configurations
├── .github/             # CI/CD workflows
└── Configuration files
```

## Main Package: `deepspeed/`

### Core Runtime (`runtime/`)

```
runtime/
├── engine.py                    # DeepSpeedEngine - main orchestrator (4,226 lines)
├── config.py                    # Configuration management (1,001 lines)
├── hybrid_engine.py             # Hybrid training/inference mode
├── utils.py                     # Runtime utilities (1,190 lines)
├── lr_schedules.py              # Learning rate schedulers (885 lines)
├── dataloader.py                # Data loading utilities
├── bf16_optimizer.py            # BF16 optimizer wrapper
├── base_optimizer.py            # Base optimizer class
├── quantize.py                  # Quantization utilities
│
├── zero/                        # ZeRO Optimization
│   ├── stage_1_and_2.py         # ZeRO-1/2 (2,901 lines)
│   ├── stage3.py                # ZeRO-3 (3,307 lines)
│   ├── partition_parameters.py  # Parameter partitioning (2,348 lines)
│   ├── parameter_offload.py     # CPU/NVMe offload
│   ├── config.py                # ZeRO configuration
│   └── muon/                    # MUON optimizer
│
├── fp16/                        # FP16 Mixed Precision
│   ├── fused_optimizer.py       # Fused FP16 optimizer
│   ├── unfused_optimizer.py     # Standard FP16 optimizer
│   └── loss_scaler.py           # Dynamic loss scaling
│
├── tensor_parallel/             # Tensor Parallelism
│   ├── tp_manager.py            # TP coordination
│   └── config.py                # TP configuration
│
├── sequence_parallel/           # Sequence Parallelism
│   └── ulysses_sp.py            # Ulysses SP (1,488 lines)
│
├── pipe/                        # Pipeline Parallelism
│   └── engine.py                # Pipeline engine (1,371 lines)
│
├── activation_checkpointing/    # Memory Optimization
│   └── checkpointing.py         # Activation checkpointing (1,142 lines)
│
├── checkpoint_engine/           # Checkpoint Management
├── data_pipeline/               # Data Efficiency
│   ├── curriculum_scheduler.py  # Curriculum learning
│   └── data_routing/            # Data routing
│
├── compression/                 # Weight Compression
├── domino/                      # DOMINO algorithm
├── superoffload/                # SuperOffload
├── zenflow/                     # ZenFlow async updates
└── swap_tensor/                 # Tensor swapping
```

### Inference Engine (`inference/`)

```
inference/
├── engine.py                    # InferenceEngine
├── config.py                    # Inference configuration
├── v2/                          # Inference Engine v2
│   └── engine_v2.py             # RaggedInferenceEngine
├── quantization/                # Inference quantization
└── [model support modules]
```

### Custom Operations (`ops/`)

```
ops/
├── adam/                        # Fused Adam/AdamW
├── adagrad/                     # Fused Adagrad
├── lamb/                        # LAMB optimizer
├── lion/                        # Lion optimizer
├── transformer/                 # Transformer kernels
├── sparse_attention/            # Sparse attention (819 lines)
├── aio/                         # Async I/O
├── gds/                         # GPU Direct Storage
├── quantizer/                   # Quantization ops
├── fp_quantizer/                # FP quantization
├── random_ltd/                  # Random token dropping
└── deepspeed4science/           # Science-specific ops
```

### Module Injection (`module_inject/`)

```
module_inject/
├── inject.py                    # Core injection logic
├── policy.py                    # Injection policies
├── layers.py                    # Optimized layers (821 lines)
├── auto_tp.py                   # Automatic tensor parallelism
├── replace_module.py            # Module replacement
├── containers/                  # Container types
├── load_checkpoint.py           # Smart checkpoint loading
└── tp_shard.py                  # TP sharding logic
```

### Communication (`comm/`)

```
comm/
├── comm.py                      # Primary API (960 lines)
├── backend.py                   # Backend abstraction
├── torch.py                     # PyTorch integration
├── ccl.py                       # Intel CCL support
├── config.py                    # Communication config
├── reduce_op.py                 # Reduction operations
└── utils.py                     # Communication utilities
```

### Other Key Modules

```
deepspeed/
├── __init__.py                  # Entry point, initialize()
├── launcher/                    # Distributed launcher
│   ├── runner.py                # Main runner
│   └── multinode_runner.py      # Multi-node setup
├── compile/                     # Compiler integration
│   ├── fx.py                    # FX graph capture
│   └── inductor.py              # Inductor backend
├── autotuning/                  # AutoTuning framework
│   └── autotuner.py             # Tuner (1,113 lines)
├── profiling/                   # Performance profiling
│   └── flops_profiler/          # FLOPs calculation (1,297 lines)
├── monitor/                     # System monitoring
├── utils/                       # Utilities
│   ├── logging.py               # Logging infrastructure
│   ├── timer.py                 # Timing utilities
│   └── groups.py                # Process groups
├── moe/                         # Mixture of Experts
├── compression/                 # Model compression
├── elasticity/                  # Elastic training
└── nvme/                        # NVMe offloading
```

## C++/CUDA Source (`csrc/`)

```
csrc/
├── adam/                        # Adam kernel
├── adagrad/                     # Adagrad kernel
├── lamb/                        # LAMB kernel
├── lion/                        # Lion kernel
├── transformer/                 # Transformer ops
│   ├── inference/               # Inference kernels
│   └── [attention, softmax, etc.]
├── spatial/                     # Spatial attention
├── sparse_attention/            # Sparse attention
├── aio/                         # Async I/O
├── gds/                         # GPU Direct Storage
├── quantization/                # Quantization
├── fp_quantizer/                # FP quantization
├── random_ltd/                  # Token dropping
└── includes/                    # Common headers
```

## Test Organization (`tests/`)

```
tests/
├── conftest.py                  # Pytest configuration
├── pytest.ini                   # Pytest settings
├── common.py                    # Test utilities
│
├── unit/                        # Unit tests (23 categories)
│   ├── accelerator/
│   ├── runtime/
│   ├── ops/
│   ├── inference/
│   ├── comm/
│   ├── checkpoint/
│   ├── compression/
│   ├── moe/
│   └── ...
│
├── model/                       # Test models
├── hybrid_engine/               # Hybrid engine tests
├── perf/                        # Performance benchmarks
└── benchmarks/                  # Benchmark suite
```

## CI/CD Workflows (`.github/workflows/`)

```
workflows/
├── formatting.yml               # Code style checks
├── python.yml                   # Python tests
├── release.yml                  # Release pipeline
│
├── cpu-torch-latest.yml         # CPU testing
├── no-torch.yml                 # Build without torch
│
├── nv-*.yml (8 files)           # NVIDIA GPU tests
│   ├── nv-a6000.yml
│   ├── nv-torch-latest-v100.yml
│   ├── nv-inference.yml
│   └── ...
│
├── amd-mi200.yml                # AMD GPU tests
├── hpu-gaudi2*.yml (2 files)    # Intel Habana tests
├── xpu-*.yml (2 files)          # Intel XPU tests
└── modal-*.yml (2 files)        # Cloud GPU tests
```

## Documentation (`docs/`)

```
docs/
├── README.md                    # Documentation index
├── _config.yml                  # Jekyll configuration
├── code-docs/                   # API documentation
├── _tutorials/                  # Tutorials
├── _posts/                      # Blog posts
└── assets/                      # Images, media
```

## Configuration Files

```
Root:
├── setup.py                     # Build configuration
├── setup.cfg                    # Package metadata
├── version.txt                  # Current version (0.18.3)
├── pyproject.toml               # Python project config
├── .pre-commit-config.yaml      # Pre-commit hooks
├── .flake8                      # Linting config
├── .clang-format                # C++ formatting
├── CONTRIBUTING.md              # Contribution guide
├── LICENSE                      # Apache 2.0
└── README.md                    # Project readme
```

## Key File Statistics

| File | Lines | Purpose |
|------|-------|---------|
| `runtime/engine.py` | 4,226 | Main training engine |
| `runtime/zero/stage3.py` | 3,307 | ZeRO Stage 3 |
| `runtime/zero/stage_1_and_2.py` | 2,901 | ZeRO Stage 1/2 |
| `runtime/zero/partition_parameters.py` | 2,348 | Parameter partitioning |
| `sequence_parallel/ulysses_sp.py` | 1,488 | Sequence parallelism |
| `runtime/pipe/engine.py` | 1,371 | Pipeline parallelism |
| `profiling/flops_profiler/profiler.py` | 1,297 | FLOPs profiling |
| `runtime/utils.py` | 1,190 | Runtime utilities |
| `checkpointing.py` | 1,142 | Activation checkpointing |
| `autotuning/autotuner.py` | 1,113 | AutoTuning |
| `runtime/config.py` | 1,001 | Configuration |

---

*Generated from commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
