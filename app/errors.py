"""Structured application errors separating user-safe messages from internal details."""

from __future__ import annotations


class RAGError(Exception):
    """Base application exception carrying a safe message for API and CLI users."""

    status_code: int = 500
    default_user_message: str = "Something went wrong while processing your request. Please try again later."

    def __init__(
        self,
        technical_message: str,
        user_message: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(technical_message)
        self.technical_message = technical_message
        self.user_message = user_message or self.default_user_message
        if status_code is not None:
            self.status_code = status_code


class QuestionValidationError(RAGError):
    """Raised when an incoming user question fails validation."""

    status_code = 422
    default_user_message = "Please enter a valid question between 1 and 1000 characters."


class ConfigurationError(RAGError):
    """Raised when required configuration, API keys, or packages are missing."""

    status_code = 500
    default_user_message = "The assistant is not fully configured. Please contact the administrator."


class KnowledgeBaseError(RAGError):
    """Raised when policy documents cannot be found, read, or parsed."""

    status_code = 500
    default_user_message = "No policy documents are available yet. Please contact the administrator."


class EmbeddingError(RAGError):
    """Raised when local embedding initialization or vector encoding fails."""

    status_code = 500
    default_user_message = (
        "The assistant could not initialize document search. Please try again later or contact the administrator."
    )


class KnowledgeIndexError(RAGError):
    """Raised when persisted indexes cannot be loaded or rebuilt."""

    status_code = 500
    default_user_message = "The document index could not be loaded or rebuilt. Please contact the administrator."


class StorageError(RAGError):
    """Raised when SQLite cache or feedback persistence fails."""

    status_code = 500
    default_user_message = "A storage error occurred while processing your request. Please try again later."
