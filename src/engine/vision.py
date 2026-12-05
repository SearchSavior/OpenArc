"""Vision helpers shared by the VLM engines."""


class VisionInputError(ValueError):
    """The request carried an image or video that cannot be decoded or preprocessed: a client error, not a model failure."""
