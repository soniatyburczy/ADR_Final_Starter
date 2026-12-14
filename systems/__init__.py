"""System registry: run_system.py and the GUI build every system through build()."""


def build(name, **options):
    if name == "baseline":
        from .baseline import Baseline
        return Baseline()
    if name == "rules":
        from .rules import Rules
        return Rules(**options)
    if name == "zeroshot":
        from .zeroshot import ZeroShot
        return ZeroShot(**options)
    if name == "llm":
        from .llm import LLM
        return LLM(**options)
    if name == "hybrid":
        from .hybrid import Hybrid
        return Hybrid(**options)
    raise ValueError(f"unknown system {name}")
