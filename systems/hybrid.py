"""Your best system, combining at least two families. For example the LLM verifying dictionary candidates."""


class Hybrid:
    def __init__(self, **options):
        """Load models here. **options carries experiment settings (see run_system.py --options)."""
        raise NotImplementedError("Implement systems/hybrid.py")

    def __call__(self, rec):
        """rec: {"id", "text", "subject_name" (may be absent)}. Return one prediction (see adrkit/schema.py)."""
        raise NotImplementedError
