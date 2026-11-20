"""Post-emission pass framework.

A pass is a callable `apply(lines: list[str], ctx, **opts) -> list[str]` registered under a name with
`@register('name', scope='stage'|'circuit')`.  `stage` passes run on one stage block (ctx.stage is set),
`circuit` passes on the assembled circuit.  build.py runs them in the order given by `--pass NAME[:stage,...]`.

Planned passes (GEN_LEDGER §3 layout): hold, affine, zpow merge, fredkin, relocate, angle LP — re-implemented
from Syed Asad Ali's v12 pipeline (Apache-2.0) when the corresponding stage goes `gen`.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

REGISTRY: dict[str, 'PassSpec'] = {}


@dataclass
class PassSpec:
    name: str
    fn: Callable
    scope: str
    doc: str


def register(name: str, scope: str = 'stage'):
    assert scope in ('stage', 'circuit')

    def deco(fn):
        REGISTRY[name] = PassSpec(name, fn, scope, (fn.__doc__ or '').strip().split('\n')[0])
        return fn
    return deco


def get(name: str) -> PassSpec:
    _load_all()
    return REGISTRY[name]


def _load_all():
    import pkgutil
    for m in pkgutil.iter_modules(__path__):
        try:
            importlib.import_module(f'{__name__}.{m.name}')
        except Exception as e:  # a broken pass must not break builds that do not use it
            print(f'[passes] skip {m.name}: {e}')


def available() -> dict[str, PassSpec]:
    _load_all()
    return dict(REGISTRY)
