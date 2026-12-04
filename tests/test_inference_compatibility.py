"""Reject package-local imports of removed builder APIs."""
import ast
from pathlib import Path

from liam_sam import build_sam


def test_package_builder_imports_have_available_targets():
    package = Path(build_sam.__file__).resolve().parent
    missing = []
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "liam_sam.build_sam":
                for alias in node.names:
                    if alias.name != "*" and not hasattr(build_sam, alias.name):
                        missing.append(f"{path.relative_to(package)}:{node.lineno}: {alias.name}")
    assert not missing, "Unavailable package builder imports: " + ", ".join(missing)
