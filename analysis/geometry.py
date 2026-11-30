"""Load the partition and geometry functions from the ORIGINAL experiment scripts.

The experiment scripts import torch and the upstream model at module level, so they
cannot be imported on a machine without the model stack. Instead we parse each source
file, extract only the named top-level function definitions (and literal constants),
check that they reference no names other than each other, builtins and numpy, and
execute them in a fresh namespace. Drawn shapes are therefore exactly the evaluated ones.
"""

from __future__ import annotations

import ast
import builtins
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ALLOWED_GLOBALS = {"np"}


def load_functions(path: Path, functions: tuple[str, ...], constants: tuple[str, ...] = ()) -> dict:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    namespace: dict = {"np": np, "__builtins__": builtins}
    body = []
    for name in functions:
        node = defs.get(name)
        if node is None:
            raise KeyError(f"{path.name}: no top-level function {name!r}")
        if node.decorator_list:
            raise ValueError(f"{path.name}:{name} is decorated; refusing to load")
        body.append(node)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in constants:
                namespace[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(constants) - set(namespace)
    if missing:
        raise KeyError(f"{path.name}: constants not found {sorted(missing)}")

    module = ast.Module(body=body, type_ignores=[])
    # Free-name guard: every name the extracted code loads must be defined inside it
    # (parameters, assignments, nested defs, loop/comprehension targets), be one of the
    # extracted functions/constants, numpy, or a builtin.
    defined = set(functions) | set(constants) | ALLOWED_GLOBALS | set(dir(builtins))
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)) and isinstance(node, ast.FunctionDef):
            defined.add(node.name)
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined:
            raise NameError(f"{path.name}: extracted code references unknown global {node.id!r}")
    exec(compile(module, str(path), "exec"), namespace)
    return {name: namespace[name] for name in (*functions, *constants)}


@lru_cache(maxsize=None)
def matched_shapes():
    """partition() of compare_region_shapes.py (square/horizontal/vertical/disconnected)."""
    return load_functions(SCRIPTS / "compare_region_shapes.py", ("partition",), ("SHAPES",))


@lru_cache(maxsize=None)
def h1_shapes():
    """10-shape partition and descriptors from the FROZEN H1 runner."""
    return load_functions(
        SCRIPTS / "final_geometry_generalization.py",
        ("grouping", "partition", "geometry_features"),
        ("TRAIN_SHAPES", "EVAL_SHAPES", "NOVEL_SHAPES", "FEATURE_NAMES"),
    )


@lru_cache(maxsize=None)
def mixed():
    return load_functions(SCRIPTS / "measure_softmax_gap.py", ("mixed_partition",))


@lru_cache(maxsize=None)
def macs():
    return load_functions(SCRIPTS / "evaluate_merged_inference.py", ("per_block_macs",))["per_block_macs"]


def region_grid(regions, side: int = 14) -> np.ndarray:
    """14x14 array of region ids (patch tokens only; CLS = token 0 is dropped)."""
    grid = np.full((side, side), -1, dtype=int)
    for rid, region in enumerate(regions):
        for token in region:
            if token == 0:
                continue
            y, x = divmod(token - 1, side)
            grid[y, x] = rid
    assert (grid >= 0).all()
    return grid
