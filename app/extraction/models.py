from typing import Annotated

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from app.signals.models import SourceDocument

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceDocument
    pages: tuple[str, ...] = Field(validation_alias=AliasChoices("pages", "text"))
    content_sha256: Sha256

    @field_validator("pages", mode="before")
    @classmethod
    def split_plain_text(cls, value: object) -> object:
        # Keep accepting text from existing converters, including leading blank pages.
        return value.split("\f") if isinstance(value, str) else value

    @field_validator("pages")
    @classmethod
    def require_text(cls, pages: tuple[str, ...]) -> tuple[str, ...]:
        if not any(page.strip() for page in pages):
            raise ValueError("extracted text is empty")
        return pages

    @property
    def text(self) -> str:
        return "\f".join(self.pages)


class TextChunk(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    source: SourceDocument
    document_sha256: Sha256
    chunk_index: int = Field(ge=0)
    page_number: int = Field(default=1, ge=1)
    text: NonEmptyString
