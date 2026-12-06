"""Detect missing pairings when a Warp device operator or its Forge target changes."""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def operators(path, alias):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found = set()
    decorators = {f"{alias}.kernel", f"{alias}.func"}
    if alias == "wp":
        decorators.add("wp.func_native")
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if ast.unparse(target) in decorators:
                    found.add(node.name)
    return found


class OperatorMapTests(unittest.TestCase):
    def test_exhaustive_map(self):
        package = ROOT / "gswarp"
        forge = package / "_internal/backends/forge"
        implementation = {
            f"{p.stem}.{name}" for p in forge.glob("*.py") for name in operators(p, "ti")
        }
        reference = {
            (p.relative_to(ROOT).as_posix(), name)
            for p in package.rglob("*.py")
            for name in operators(p, "wp")
        }
        entries = set()
        module = None
        for line in (ROOT / "docs/forge_operator_map.md").read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                module = line[3:]
            elif line.startswith("| `"):
                warp_name, forge_names, _ = line.strip("|").split("|")
                key = (module, warp_name.strip().strip("`"))
                self.assertNotIn(key, entries)
                entries.add(key)
                targets = re.findall(r"`([\w.]+)`", forge_names)
                self.assertTrue(targets, key)
                self.assertFalse(set(targets) - implementation, key)
        self.assertEqual(reference, entries)
