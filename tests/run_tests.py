#!/usr/bin/env python3
"""
Test runner script for Commutr unit tests.

Usage:
    python run_tests.py                 # Run all tests
    python run_tests.py --unit          # Run only unit tests
    python run_tests.py --integration   # Run only integration tests
    python run_tests.py --coverage      # Run with coverage report
    python run_tests.py --verbose       # Verbose output
"""

import subprocess
import sys
from pathlib import Path


def run_tests(args):
    """Run pytest with specified arguments."""
    cmd = ["pytest"]

    # Add test directory
    test_dir = Path(__file__).parent / "tests"

    if "--unit" in args:
        # Run only unit tests
        cmd.extend(
            [
                str(test_dir / "test_tools_unit.py"),
                str(test_dir / "test_llm_agent_unit.py"),
                str(test_dir / "test_route_optimizer_unit.py"),
                str(test_dir / "test_circuit_breaker.py"),
                str(test_dir / "test_fallback_chain.py"),
            ]
        )
    elif "--integration" in args:
        # Run only integration tests
        cmd.extend(
            [
                str(test_dir / "test_weather.py"),
                str(test_dir / "test_wmata.py"),
                str(test_dir / "test_agentic_loop.py"),
            ]
        )
    else:
        # Run all tests
        cmd.append(str(test_dir))

    # Add verbose flag
    if "--verbose" in args or "-v" in args:
        cmd.append("-v")
    else:
        cmd.append("-v")  # Default to verbose

    # Add output options
    cmd.append("-s")  # Show print statements

    # Add coverage if requested
    if "--coverage" in args:
        cmd.extend(
            [
                "--cov=src",
                "--cov-report=html",
                "--cov-report=term",
            ]
        )

    # Add markers
    cmd.extend(
        [
            "-m",
            "not slow",  # Skip slow tests by default
        ]
    )

    # Add failed first flag (run previously failed tests first)
    cmd.append("--failed-first")

    print(f"Running: {' '.join(cmd)}\n")
    print("=" * 80)

    # Run tests
    result = subprocess.run(cmd, check=False)

    return result.returncode


def main():
    """Main entry point."""
    print("\n" + "=" * 80)
    print("COMMUTR TEST SUITE")
    print("=" * 80)

    args = sys.argv[1:]

    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0

    # Show test categories
    print("\nTest Categories:")
    print("  • Unit Tests: Test individual components with mocks")
    print("  • Integration Tests: Test with real APIs (may be slow)")
    print("  • Circuit Breaker Tests: Test error handling patterns")
    print("  • Fallback Chain Tests: Test graceful degradation")

    if "--unit" in args:
        print("\n→ Running UNIT TESTS only")
    elif "--integration" in args:
        print("\n→ Running INTEGRATION TESTS only")
    else:
        print("\n→ Running ALL TESTS")

    if "--coverage" in args:
        print("→ Generating coverage report")

    print("\n" + "=" * 80 + "\n")

    # Run tests
    exit_code = run_tests(args)

    # Summary
    print("\n" + "=" * 80)
    if exit_code == 0:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
    print("=" * 80)

    if "--coverage" in args:
        print("\n📊 Coverage report: htmlcov/index.html")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
