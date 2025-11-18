# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import json
import os
import tempfile
import pytest
import sys

# Add scripts directory to path for importing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts'))

from check_critical_vulns import check_vulnerabilities


class TestCheckCriticalVulns:
    """Tests for the check_critical_vulns.py script."""

    def test_no_vulnerabilities_empty_list(self):
        """Test with empty vulnerability list."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump([], f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 0

    def test_no_vulnerabilities_with_clean_deps(self):
        """Test with dependencies that have no vulnerabilities."""
        data = [
            {"name": "numpy", "version": "1.24.0", "vulns": []},
            {"name": "torch", "version": "2.0.0", "vulns": []}
        ]
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 0

    def test_critical_vulnerability_found(self):
        """Test detection of critical vulnerabilities in list format."""
        data = [
            {
                "name": "vulnerable-package",
                "version": "1.0.0",
                "vulns": [
                    {
                        "id": "CVE-2023-12345",
                        "fix_versions": ["1.0.1"],
                        "description": "Critical security issue"
                    }
                ]
            }
        ]
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 1

    def test_dict_format_with_severity(self):
        """Test handling of dict format with severity field."""
        data = {
            "dependencies": [
                {
                    "name": "vulnerable-package",
                    "vulns": [
                        {
                            "id": "CVE-2023-12345",
                            "severity": "HIGH",
                            "description": "High severity issue"
                        }
                    ]
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 1

    def test_dict_format_low_severity(self):
        """Test that low severity vulnerabilities pass."""
        data = {
            "dependencies": [
                {
                    "name": "some-package",
                    "vulns": [
                        {
                            "id": "CVE-2023-99999",
                            "severity": "LOW",
                            "description": "Low severity issue"
                        }
                    ]
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 0

    def test_dict_format_medium_severity(self):
        """Test that medium severity vulnerabilities pass."""
        data = {
            "dependencies": [
                {
                    "name": "some-package",
                    "vulns": [
                        {
                            "id": "CVE-2023-88888",
                            "severity": "MEDIUM",
                            "description": "Medium severity issue"
                        }
                    ]
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 0

    def test_file_not_found(self):
        """Test handling of missing audit file."""
        result = check_vulnerabilities("/nonexistent/path/audit.json")
        assert result == 1

    def test_invalid_json(self):
        """Test handling of invalid JSON."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("not valid json")
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        assert result == 1

    def test_multiple_vulnerabilities_mixed_severity(self):
        """Test with multiple vulnerabilities of different severities."""
        data = {
            "dependencies": [
                {
                    "name": "package-a",
                    "vulns": [
                        {"id": "CVE-2023-1", "severity": "LOW", "description": "Low"}
                    ]
                },
                {
                    "name": "package-b",
                    "vulns": [
                        {"id": "CVE-2023-2", "severity": "CRITICAL", "description": "Critical"}
                    ]
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = check_vulnerabilities(f.name)
            os.unlink(f.name)

        # Should fail because there's a CRITICAL vulnerability
        assert result == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
