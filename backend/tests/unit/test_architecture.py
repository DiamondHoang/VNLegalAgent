"""Kiểm tra ranh giới module theo constitution, Nguyên tắc II (hướng phụ thuộc một chiều)."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "vnlegalagent"

# Gói -> các gói dự án mà nó được phép import (ngoài chính nó).
ALLOWED: dict[str, set[str]] = {
    "contracts": set(),
    "ports": {"contracts"},
    "agents": {"contracts", "ports", "config"},  # 7 agent theo figures/architecture.png
    "infrastructure": {"contracts", "ports", "config"},
    "orchestration": {"contracts", "ports", "agents", "config"},
}


def _project_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
            if node.module == "vnlegalagent":
                names = [f"vnlegalagent.{alias.name}" for alias in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] == "vnlegalagent" and len(parts) > 1:
                found.add(parts[1])
    return found


@pytest.mark.parametrize("package", sorted(ALLOWED))
def test_package_imports_only_allowed_packages(package: str) -> None:
    package_dir = SRC / package
    if not package_dir.exists():
        pytest.skip(f"{package} chưa có")
    allowed = ALLOWED[package] | {package}
    violations = {
        f"{path.relative_to(SRC)} -> {name}"
        for path in package_dir.rglob("*.py")
        for name in _project_imports(path) - allowed
    }
    assert not violations, sorted(violations)
