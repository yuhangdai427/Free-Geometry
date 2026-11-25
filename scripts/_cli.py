"""Shared command-line helpers of the scripts (not a public module)."""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the package root

import yaml  # noqa: E402


_FLOAT = re.compile(r'[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+')


def _number(value):
    """YAML 1.1 reads exponent notation without a dot ('1e-6') as a string; turn it into a float."""
    return float(value) if isinstance(value, str) and _FLOAT.fullmatch(value) else value


def parse_overrides(items: list) -> dict:
    """['students.views=[32]', 'students.per_step=1'] -> nested dict; values are parsed as YAML."""
    out: dict = {}
    for it in items:
        key, _, val = it.partition('=')
        if not _:
            raise SystemExit(f'--set expects KEY=VALUE, got {it!r}')
        d = out
        *parents, leaf = key.split('.')
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = (
            '' if val in ('', "''", '""') else _number(yaml.safe_load(val))
        )  # an empty value stays an empty string
    return out
