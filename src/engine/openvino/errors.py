"""Errors shared by the CPU preprocessing and the device runtime (no OpenVINO import)."""


class VisionInputError(ValueError):
    """Malformed or unsupported media or prompt for this model: a client error, the model stays usable."""


class ContextLengthError(ValueError):
    """A request does not fit in the model's ``max_model_len``: a client error, the model stays usable."""
