#!/usr/bin/env python3
"""Fix critical ruff issues in src/ directory.

This script fixes:
1. DTZ001/DTZ005: Add timezone to datetime objects
2. RUF012: Add ClassVar annotation to mutable class attributes
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str]) -> tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr)."""
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def fix_datetime_timezone_issues():
    """Fix DTZ001 and DTZ005 issues in src/ directory."""
    print("🔍 Finding datetime timezone issues in src/...")

    # Find all DTZ001/DTZ005 issues in src/
    returncode, stdout, _stderr = run_command(
        ["ruff", "check", "src/", "--select", "DTZ001,DTZ005", "--output-format", "json"]
    )

    if returncode == 0 and not stdout.strip():
        print("✅ No datetime timezone issues found in src/")
        return True

    print(f"\n📋 Found datetime issues:\n{stdout}")

    # Try to auto-fix
    print("\n🔧 Attempting auto-fix...")
    returncode, stdout, _stderr = run_command(
        ["ruff", "check", "src/", "--select", "DTZ001,DTZ005", "--fix"]
    )

    if returncode == 0:
        print("✅ Auto-fixed datetime timezone issues")
        return True
    print("⚠️  Some datetime issues may need manual fixing")
    print(f"Output: {stdout}")
    return False


def fix_classvar_issues():
    """Fix RUF012 issues (mutable class attributes)."""
    print("\n🔍 Finding ClassVar issues in src/...")

    # Find all RUF012 issues in src/
    returncode, stdout, _stderr = run_command(
        ["ruff", "check", "src/", "--select", "RUF012", "--output-format", "json"]
    )

    if returncode == 0 and not stdout.strip():
        print("✅ No ClassVar issues found in src/")
        return True

    print(f"\n📋 Found ClassVar issues:\n{stdout}")

    # These typically need manual fixing - provide guidance
    print("\n⚠️  RUF012 requires manual fixes:")
    print("   Add 'from typing import ClassVar' and annotate mutable class attributes")
    print("   Example: _instances = {} → _instances: ClassVar[dict] = {}")

    return False


def verify_tests_ignored():
    """Verify that test files are properly ignored."""
    print("\n🔍 Verifying test files are ignored...")

    # Check that DTZ rules are ignored in tests
    returncode, _stdout, _stderr = run_command(
        [
            "ruff",
            "check",
            "tests/",
            "--select",
            "DTZ001,DTZ005,RUF012",
        ]
    )

    if returncode == 0:
        print("✅ Test files properly ignore DTZ and RUF012 rules")
        return True
    print("⚠️  Test files still showing some violations")
    print("This is expected if pre-commit cache needs clearing")
    return False


def main():
    """Run all fixes."""
    print("=" * 60)
    print("🔧 Fixing Critical Ruff Issues")
    print("=" * 60)

    # Ensure we're in project root
    project_root = Path(__file__).parent.parent
    print(f"\n📁 Project root: {project_root}")

    # Run fixes
    datetime_ok = fix_datetime_timezone_issues()
    classvar_ok = fix_classvar_issues()
    tests_ok = verify_tests_ignored()

    # Summary
    print("\n" + "=" * 60)
    print("📊 Summary")
    print("=" * 60)
    print(f"  Datetime timezone fixes: {'✅ FIXED' if datetime_ok else '⚠️  NEEDS MANUAL REVIEW'}")
    print(f"  ClassVar annotations: {'✅ FIXED' if classvar_ok else '⚠️  NEEDS MANUAL FIXES'}")
    print(f"  Test files ignored: {'✅ VERIFIED' if tests_ok else '⚠️  MAY NEED CACHE CLEAR'}")

    print("\n💡 Next steps:")
    print("  1. Review the changes made by auto-fix")
    print("  2. Manually fix any ClassVar issues (RUF012)")
    print("  3. Clear pre-commit cache: pre-commit clean")
    print("  4. Run: pre-commit run --all-files")

    return 0 if (datetime_ok and classvar_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
