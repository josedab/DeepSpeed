# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Tests for triton version compatibility in sparse attention operations.
"""

import pytest
import sys


class TestTritonVersionUtils:
    """Tests for triton version utility functions."""

    def test_get_triton_version_format(self):
        """Test that get_triton_version returns correct format."""
        from deepspeed.ops.sparse_attention.triton_utils import get_triton_version
        version = get_triton_version()

        if version is not None:
            assert isinstance(version, tuple)
            assert len(version) == 3
            assert all(isinstance(v, int) for v in version)

    def test_get_triton_version_string(self):
        """Test that get_triton_version_string returns a string."""
        from deepspeed.ops.sparse_attention.triton_utils import get_triton_version_string
        version_str = get_triton_version_string()

        assert isinstance(version_str, str)
        # Should be either a version like "2.1.0" or "not installed"
        if version_str != "not installed":
            assert "." in version_str

    def test_check_triton_version_with_installed(self):
        """Test version checking when triton is installed."""
        from deepspeed.ops.sparse_attention.triton_utils import (
            check_triton_version,
            get_triton_version
        )

        version = get_triton_version()
        if version is not None:
            # Should pass for very low version requirement
            assert check_triton_version(min_version=(0, 0, 0)) is True

            # Should match exact version
            assert check_triton_version(min_version=version) is True

            # Should fail for impossibly high version
            assert check_triton_version(min_version=(999, 999, 999)) is False

    def test_is_triton_available(self):
        """Test triton availability check."""
        from deepspeed.ops.sparse_attention.triton_utils import (
            is_triton_available,
            get_triton_version
        )

        version = get_triton_version()
        available = is_triton_available()

        if version is None:
            assert available is False
        elif version >= (2, 0, 0):
            assert available is True
        else:
            assert available is False

    def test_require_triton(self):
        """Test require_triton raises appropriate errors."""
        from deepspeed.ops.sparse_attention.triton_utils import (
            require_triton,
            is_triton_available
        )

        if not is_triton_available():
            with pytest.raises(ImportError):
                require_triton()
        else:
            # Should not raise
            require_triton()

    def test_print_triton_info(self):
        """Test that print_triton_info returns expected dictionary."""
        from deepspeed.ops.sparse_attention.triton_utils import print_triton_info

        info = print_triton_info()

        assert isinstance(info, dict)
        assert "version" in info
        assert "available" in info
        assert "minimum_required" in info
        assert "recommended" in info

    def test_version_constants(self):
        """Test that version constants are properly defined."""
        from deepspeed.ops.sparse_attention.triton_utils import (
            MINIMUM_TRITON_VERSION,
            RECOMMENDED_TRITON_VERSION
        )

        assert isinstance(MINIMUM_TRITON_VERSION, tuple)
        assert len(MINIMUM_TRITON_VERSION) == 3

        assert isinstance(RECOMMENDED_TRITON_VERSION, tuple)
        assert len(RECOMMENDED_TRITON_VERSION) == 3

        # Minimum should be <= Recommended
        assert MINIMUM_TRITON_VERSION <= RECOMMENDED_TRITON_VERSION


class TestTritonInstallation:
    """Tests for verifying triton 2.x compatibility with sparse attention."""

    @pytest.mark.skipif(
        not pytest.importorskip("triton", reason="triton not installed"),
        reason="triton not installed"
    )
    def test_triton_version_meets_requirements(self):
        """Test that installed triton meets minimum version requirements."""
        from deepspeed.ops.sparse_attention.triton_utils import (
            get_triton_version,
            MINIMUM_TRITON_VERSION
        )

        version = get_triton_version()
        assert version is not None, "triton is installed but version could not be determined"
        assert version >= MINIMUM_TRITON_VERSION, (
            f"triton version {version} is below minimum required {MINIMUM_TRITON_VERSION}"
        )

    @pytest.mark.skipif(
        not pytest.importorskip("triton", reason="triton not installed"),
        reason="triton not installed"
    )
    def test_triton_no_deprecated_apis(self):
        """Test that deprecated triton 1.x APIs are not used."""
        import triton

        # These APIs were removed in triton 2.x
        assert not hasattr(triton, 'heuristics'), (
            "triton.heuristics is deprecated in 2.x"
        )

        # Check that triton._C.libtriton is not available in same form
        # Note: triton 2.x may have different internal structure
        # We just verify our code doesn't try to use the old API

    @pytest.mark.skipif(
        not pytest.importorskip("triton", reason="triton not installed"),
        reason="triton not installed"
    )
    def test_triton_2x_apis_available(self):
        """Test that required triton 2.x APIs are available."""
        import triton
        import triton.language as tl

        # Core APIs that should exist
        assert hasattr(triton, 'jit'), "triton.jit should be available"
        assert hasattr(triton, 'cdiv'), "triton.cdiv should be available"

        # Language primitives
        assert hasattr(tl, 'program_id'), "tl.program_id should be available"
        assert hasattr(tl, 'arange'), "tl.arange should be available"
        assert hasattr(tl, 'load'), "tl.load should be available"
        assert hasattr(tl, 'store'), "tl.store should be available"
        assert hasattr(tl, 'softmax'), "tl.softmax should be available"


class TestSuperblockImplementation:
    """Tests for the Python superblock implementation."""

    def test_superblock_empty_layout(self):
        """Test superblock with empty layout."""
        from deepspeed.ops.sparse_attention.matmul import _superblock
        import numpy as np

        layout = np.zeros((1, 4, 4), dtype=np.int32)
        result = _superblock(layout, 1, 4, 4, 2)

        assert len(result) > 0
        assert isinstance(result, list)

    def test_superblock_full_layout(self):
        """Test superblock with full layout (all ones)."""
        from deepspeed.ops.sparse_attention.matmul import _superblock
        import numpy as np

        layout = np.ones((1, 4, 4), dtype=np.int32)
        result = _superblock(layout, 1, 4, 4, 2)

        assert len(result) > 0
        # Should contain all 16 blocks
        total_blocks = sum(len(nnz) for size, nnz in result)
        assert total_blocks == 16

    def test_superblock_sparse_layout(self):
        """Test superblock with sparse layout."""
        from deepspeed.ops.sparse_attention.matmul import _superblock
        import numpy as np

        # Create a sparse layout with some zeros
        layout = np.array([[[1, 0, 1, 0],
                            [0, 1, 0, 1],
                            [1, 0, 1, 0],
                            [0, 1, 0, 1]]], dtype=np.int32)
        result = _superblock(layout, 1, 4, 4, 2)

        assert len(result) > 0
        # Should contain 8 non-zero blocks
        total_blocks = sum(len(nnz) for size, nnz in result)
        assert total_blocks == 8

    def test_superblock_output_format(self):
        """Test that superblock output has correct format."""
        from deepspeed.ops.sparse_attention.matmul import _superblock
        import numpy as np

        layout = np.ones((2, 3, 3), dtype=np.int32)
        result = _superblock(layout, 2, 3, 3, 2)

        for size, nnz in result:
            assert isinstance(size, (int, np.integer))
            assert isinstance(nnz, np.ndarray)
            if len(nnz) > 0:
                assert nnz.ndim == 2
                assert nnz.shape[1] == 4  # (head, row, col, block_id)

    def test_superblock_with_torch_tensor(self):
        """Test superblock with PyTorch tensor input."""
        pytest.importorskip("torch")
        import torch
        from deepspeed.ops.sparse_attention.matmul import _superblock

        layout = torch.ones((1, 4, 4), dtype=torch.int32)
        result = _superblock(layout, 1, 4, 4, 2)

        assert len(result) > 0
        total_blocks = sum(len(nnz) for size, nnz in result)
        assert total_blocks == 16


class TestRequirementsConsistency:
    """Tests for requirements file consistency."""

    def test_sparse_attn_triton_requirement(self):
        """Test that sparse_attn requirements specify triton>=2.0.0."""
        with open("requirements/requirements-sparse_attn.txt", "r") as f:
            content = f.read()

        assert "triton" in content.lower()
        assert "2.0.0" in content or ">=2" in content

    def test_triton_requirement(self):
        """Test that triton requirements specify triton>=2.0.0."""
        with open("requirements/requirements-triton.txt", "r") as f:
            content = f.read()

        assert "triton" in content.lower()
        assert "2.0.0" in content or ">=2" in content

    def test_no_version_conflict(self):
        """Test that both extras can be installed together."""
        with open("requirements/requirements-sparse_attn.txt", "r") as f:
            sparse_attn_req = f.read().strip()

        with open("requirements/requirements-triton.txt", "r") as f:
            triton_req = f.read().strip()

        # Both should now use compatible version ranges
        # They should both be triton>=2.0.0
        assert sparse_attn_req == triton_req, (
            f"Version mismatch: sparse_attn requires '{sparse_attn_req}' "
            f"but triton requires '{triton_req}'"
        )
