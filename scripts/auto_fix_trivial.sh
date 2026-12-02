#!/bin/bash
# Auto-fix trivial ruff issues that are safe to automatically correct

set -e

echo "🔧 Auto-fixing trivial ruff issues..."
echo ""

# Fix quote style (single quotes to double quotes or vice versa)
echo "📝 Fixing quote style (Q000)..."
uv run ruff check --config pyproject.toml --fix --select Q000 .

# Fix superfluous else after return
echo "📝 Fixing superfluous else statements (RET505)..."
uv run ruff check --config pyproject.toml --fix --select RET505 .

# Fix unused imports
echo "📝 Removing unused imports (F401)..."
uv run ruff check --config pyproject.toml --fix --select F401 .

# Fix f-strings without placeholders
echo "📝 Fixing f-strings (F541)..."
uv run ruff check --config pyproject.toml --fix --select F541 .

# Fix subprocess.run without check
echo "📝 Fixing subprocess.run (PLW1510)..."
uv run ruff check --config pyproject.toml --fix --select PLW1510 .

echo ""
echo "✅ Auto-fixes complete!"
echo ""
echo "Next steps:"
echo "  1. Review the changes made"
echo "  2. Run: rm -rf .ruff_cache && pre-commit clean"
echo "  3. Run: pre-commit run --all-files"
