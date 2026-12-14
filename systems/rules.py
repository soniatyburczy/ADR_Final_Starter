"""Dictionaries + spaCy + rules you write. No neural models, no network, CPU only: the grader re-runs this system in a sandbox."""


class Rules:
    def __init__(self, **options):
        """Load models here. **options carries experiment settings (see run_system.py --options)."""
        raise NotImplementedError("Implement systems/rules.py")

    def __call__(self, rec):
        """rec: {"id", "text", "subject_name" (may be absent)}. Return one prediction (see adrkit/schema.py)."""
        raise NotImplementedError
