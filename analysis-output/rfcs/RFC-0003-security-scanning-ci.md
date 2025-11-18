# RFC-0003: Add Security Scanning to CI

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Based On:** Commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`

## Summary

Add automated security scanning to CI pipeline using pip-audit and dependency vulnerability checks.

## Motivation

DeepSpeed currently has no automated security scanning:

- No pip-audit or similar tool in CI
- docutils<0.18 cap may block security updates
- No automated CVE monitoring
- Security issues discovered reactively

### Risk

As DeepSpeed is used for production LLM training, security vulnerabilities could:
- Expose training data
- Compromise model weights
- Enable supply chain attacks

## Detailed Design

### 1. Add pip-audit to CI

```yaml
# .github/workflows/security-audit.yml
name: Security Audit
on:
  push:
    branches: [master]
  pull_request:
  schedule:
    - cron: '0 0 * * *'  # Daily

jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'

      - name: Install dependencies
        run: |
          pip install pip-audit
          pip install -e .[dev]

      - name: Run pip-audit
        run: |
          pip-audit --require-hashes --strict

      - name: Check for critical vulnerabilities
        run: |
          pip-audit --format json > audit.json
          python scripts/check_critical_vulns.py audit.json
```

### 2. Critical Vulnerability Check Script

```python
# scripts/check_critical_vulns.py
import json
import sys

def check_vulnerabilities(audit_file):
    with open(audit_file) as f:
        results = json.load(f)

    critical = []
    for vuln in results.get('vulnerabilities', []):
        if vuln.get('severity', '').upper() in ['CRITICAL', 'HIGH']:
            critical.append(vuln)

    if critical:
        print("CRITICAL/HIGH vulnerabilities found:")
        for v in critical:
            print(f"  - {v['name']}: {v['id']} ({v['severity']})")
        sys.exit(1)

    print("No critical vulnerabilities found")
    sys.exit(0)

if __name__ == '__main__':
    check_vulnerabilities(sys.argv[1])
```

### 3. Dependabot Configuration

```yaml
# .github/dependabot.yml
version: 2
updates:
  - package-ecosystem: "pip"
    directory: "/"
    schedule:
      interval: "weekly"
    open-pull-requests-limit: 5
    groups:
      security:
        patterns:
          - "*"
        update-types:
          - "security"
```

## Implementation Plan

| Day | Task |
|-----|------|
| 1 | Add pip-audit workflow |
| 1 | Create check script |
| 2 | Add Dependabot config |
| 2 | Test and document |

**Total Effort:** 2 days

## Success Criteria

- [ ] All PRs scanned for vulnerabilities
- [ ] Daily scans on master
- [ ] Critical vulnerabilities block merge
- [ ] Dependabot raises PRs for security updates

## Backwards Compatibility

No breaking changes. Additional CI check only.

---

*RFC based on analysis of commit `4cb26cabfbdfb2dddf9f5744fdf555dde9a9396e`*
