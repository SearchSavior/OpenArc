from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class OpenArcBenchRequest(BaseModel):
    model: str
    input_ids: Optional[List[int]] = None
    prompt: Optional[str] = None
    input_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Synthesize the input server-side: this many random tokens (after "
            "`depth`) from the loaded model's tokenizer. LLMs get input_ids, VLMs "
            "get a prompt calibrated to the same token count."
        ),
    )
    depth: int = Field(
        default=0,
        ge=0,
        description=(
            "With input_tokens: random tokens prepended as synthetic prior "
            "context. Total prompt length is depth + input_tokens."
        ),
    )
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None

    @model_validator(mode="after")
    def exactly_one_input(self) -> "OpenArcBenchRequest":
        provided = [
            self.input_ids is not None and len(self.input_ids) > 0,
            self.prompt is not None and self.prompt != "",
            self.input_tokens is not None,
        ]
        if sum(provided) != 1:
            raise ValueError(
                "Provide exactly one of: input_ids (non-empty list), prompt "
                "(non-empty string) or input_tokens (positive integer)."
            )
        if self.depth and self.input_tokens is None:
            raise ValueError("depth is only valid together with input_tokens.")
        return self


class InspectIRRequest(BaseModel):
    path: str = Field(description="OpenVINO .xml file, or a directory containing IR files.")
    search_targets: List[str] = Field(
        default_factory=list,
        description="Op type names to count (case-insensitive); entries may be comma delimited.",
    )
