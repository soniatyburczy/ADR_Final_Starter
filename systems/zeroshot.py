"""A neural model that is NOT trained by you and NOT an LLM, driven by label names (GLiNER, GLiREL, an NLI model)."""


class ZeroShot:
    def __init__(self, **options):
        """Load models here. **options carries experiment settings (see run_system.py --options)."""
        raise NotImplementedError("Implement systems/zeroshot.py")

    def __call__(self, rec):
        """rec: {"id", "text", "subject_name" (may be absent)}. Return one prediction (see adrkit/schema.py)."""
        raise NotImplementedError
