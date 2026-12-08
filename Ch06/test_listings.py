"""Maintainer check: the code here matches the chapter's listings.

This is not part of working through the chapter. It reads the chapter manuscript,
pulls out every listing, and compares it with the corresponding code in this
folder, so that a listing and the code it describes cannot drift apart.

Python listings are compared as syntax trees: every function, class and assignment a
listing defines must appear in its module with the same tree (comments, annotation
markers such as `#A` and formatting do not matter; every name does). The CUDA
listings are compared token by token with kernels.cu, which holds nothing else.

    MDPP_CH06_MANUSCRIPT=/path/to/manuscript.md python -m pytest test_listings.py

Skips cleanly when the manuscript is not available.
"""

from __future__ import annotations

import ast
import inspect
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "..", "mdpp-book", "chapters", "ch06a-convolution-weak-boundaries",
                       "manuscript", "ch06a-draft-v17.md")
MANUSCRIPT = os.environ.get("MDPP_CH06_MANUSCRIPT", DEFAULT)

if not os.path.exists(MANUSCRIPT):
    pytest.skip("chapter manuscript not available", allow_module_level=True)

TEXT = open(MANUSCRIPT, encoding="utf-8").read()

# The module that holds each Python listing.
PYTHON_LISTINGS = {
    "6.2": "image_convolution",
    "6.4": "cnn",
    "6.5": "cnn",
    "6.6": "distributed_cnn",
    "6.7": "distributed_cnn",
    "6.8": "collective_cnn",
    "6.9": "regions",
    "6.10": "regions",
    "6.11": "independent_regions",
    "6.12": "region_coordinator",
}
CUDA_LISTINGS = ("6.1", "6.3")


# ------------------------------------------------------------ extraction

def numbered_listings():
    """{'6.2': ('python', code), ...} for every '**Listing 6.N ...**' with a code block."""
    out = {}
    for m in re.finditer(r"\*\*Listing (6\.\d+)[^\n]*\*\*\s*\n+```(\w+)\n(.*?)```", TEXT, re.S):
        out[m.group(1)] = (m.group(2), m.group(3))
    return out


def definitions(tree):
    """{name: node} for the functions, classes and assignments at the top of a tree."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = node
    return out


def dump(node):
    return ast.dump(node, include_attributes=False)


def mismatches(listing_code, module):
    text_defs = definitions(ast.parse(listing_code))
    repo_defs = definitions(ast.parse(inspect.getsource(module)))
    return [name for name, node in text_defs.items()
            if name not in repo_defs or dump(node) != dump(repo_defs[name])]


# ------------------------------------------------------------ Python listings

def test_every_listing_is_checked():
    found = numbered_listings()
    assert sorted(found, key=lambda k: int(k.split(".")[1])) == \
        [f"6.{i}" for i in range(1, 13)]
    assert set(PYTHON_LISTINGS) | set(CUDA_LISTINGS) == set(found)
    assert all(found[k][0] == "python" for k in PYTHON_LISTINGS)
    assert all(found[k][0] == "cpp" for k in CUDA_LISTINGS)


@pytest.mark.parametrize("number", sorted(PYTHON_LISTINGS, key=lambda k: int(k.split(".")[1])))
def test_python_listing_matches_repo(number):
    code = numbered_listings()[number][1]
    assert definitions(ast.parse(code)), f"listing {number} defines nothing"
    module = __import__(PYTHON_LISTINGS[number])
    assert mismatches(code, module) == [], f"listing {number}: listing and repository differ"


def test_check_catches_a_name_mismatch():
    """The comparison fails on exactly the kind of error it exists for."""
    import regions

    code = numbered_listings()["6.10"][1].replace("o.h + 2 * r, o.w", "o.w + 2 * r, o.h")
    assert mismatches(code, regions) == ["region_forward"]


# ------------------------------------------------------------ CUDA listings

def _cuda_tokens(code):
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"#[A-Z]\b", "", code)
    return re.findall(r"[A-Za-z_]\w*|\d+\.\d*f?|\d+|\S", code)


def test_cuda_listings_are_the_kernel_file():
    kernel = open(os.path.join(HERE, "kernels.cu"), encoding="utf-8").read()
    expected = []
    for number in CUDA_LISTINGS:
        expected += _cuda_tokens(numbered_listings()[number][1])
    assert _cuda_tokens(kernel) == expected
