#!/usr/bin/env python
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

"""
Check pip-audit JSON output for critical and high severity vulnerabilities.

Usage:
    python scripts/check_critical_vulns.py audit.json

Exit codes:
    0 - No critical/high vulnerabilities found
    1 - Critical/high vulnerabilities found or error occurred
"""

import json
import sys


def check_vulnerabilities(audit_file):
    """
    Parse pip-audit JSON output and check for critical/high severity vulnerabilities.

    Args:
        audit_file: Path to the pip-audit JSON output file

    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    try:
        with open(audit_file) as f:
            results = json.load(f)
    except FileNotFoundError:
        print(f"Error: Audit file '{audit_file}' not found")
        return 1
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse JSON from '{audit_file}': {e}")
        return 1

    critical = []
    all_vulns = []

    # pip-audit JSON format can vary - handle both list and dict formats
    if isinstance(results, list):
        # Newer pip-audit format: list of dependencies with vulnerabilities
        for dep in results:
            dep_name = dep.get('name', 'unknown')
            vulns = dep.get('vulns', [])
            for vuln in vulns:
                vuln_id = vuln.get('id', 'unknown')
                # pip-audit may not always include severity, default to checking all
                severity = vuln.get('fix_versions', [])
                description = vuln.get('description', 'No description')

                vuln_info = {
                    'name': dep_name,
                    'id': vuln_id,
                    'description': description,
                    'fix_versions': severity
                }
                all_vulns.append(vuln_info)
                # Since pip-audit doesn't always provide severity,
                # treat all vulnerabilities as potentially critical
                critical.append(vuln_info)
    elif isinstance(results, dict):
        # Handle dict format with 'dependencies' or 'vulnerabilities' key
        deps = results.get('dependencies', results.get('vulnerabilities', []))
        for dep in deps:
            if isinstance(dep, dict):
                dep_name = dep.get('name', 'unknown')
                vulns = dep.get('vulns', dep.get('vulnerabilities', []))
                for vuln in vulns:
                    if isinstance(vuln, dict):
                        vuln_id = vuln.get('id', vuln.get('vulnerability_id', 'unknown'))
                        severity = vuln.get('severity', '').upper()
                        description = vuln.get('description', 'No description')

                        vuln_info = {
                            'name': dep_name,
                            'id': vuln_id,
                            'severity': severity,
                            'description': description
                        }
                        all_vulns.append(vuln_info)

                        if severity in ['CRITICAL', 'HIGH', '']:
                            # Empty severity means unknown, treat as potentially critical
                            critical.append(vuln_info)

    if critical:
        print(f"Found {len(critical)} CRITICAL/HIGH severity vulnerabilities:\n")
        for v in critical:
            severity = v.get('severity', 'UNKNOWN')
            print(f"  Package: {v['name']}")
            print(f"  ID: {v['id']}")
            print(f"  Severity: {severity}")
            if 'fix_versions' in v and v['fix_versions']:
                print(f"  Fix versions: {', '.join(v['fix_versions'])}")
            print()

        print("Please address these vulnerabilities before merging.")
        return 1

    if all_vulns:
        print(f"Found {len(all_vulns)} vulnerabilities (none CRITICAL/HIGH)")
    else:
        print("No vulnerabilities found")

    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python check_critical_vulns.py <audit.json>")
        sys.exit(1)

    sys.exit(check_vulnerabilities(sys.argv[1]))
