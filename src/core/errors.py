"""Centralised application error hierarchy."""

from __future__ import annotations


class AppError(Exception):
    """Base class for all domain errors; maps to an HTTP response."""

    def __init__(self, message: str, code: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class NotFoundError(AppError):
    def __init__(self, resource: str, identifier: str) -> None:
        super().__init__(
            message=f"{resource} '{identifier}' not found",
            code="NOT_FOUND",
            status_code=404,
        )


class ValidationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message=message, code="VALIDATION_ERROR", status_code=422)


class ConflictError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message=message, code="CONFLICT", status_code=409)


class ServiceUnavailableError(AppError):
    def __init__(self, service: str) -> None:
        super().__init__(
            message=f"Service '{service}' is currently unavailable",
            code="SERVICE_UNAVAILABLE",
            status_code=503,
        )


class ConfigurationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message=message, code="CONFIGURATION_ERROR", status_code=500)


class UnsupportedFileTypeError(AppError):
    def __init__(self, file_type: str) -> None:
        super().__init__(
            message=f"File type '{file_type}' is not supported",
            code="UNSUPPORTED_FILE_TYPE",
            status_code=415,
        )


class FileTooLargeError(AppError):
    def __init__(self, max_mb: int) -> None:
        super().__init__(
            message=f"File exceeds the maximum allowed size of {max_mb} MB",
            code="FILE_TOO_LARGE",
            status_code=413,
        )


class DuplicateDocumentError(AppError):
    def __init__(self, content_hash: str) -> None:
        super().__init__(
            message=f"A document with content hash '{content_hash}' already exists",
            code="DUPLICATE_DOCUMENT",
            status_code=409,
        )


class SSRFError(AppError):
    def __init__(self, url: str) -> None:
        super().__init__(
            message=f"URL '{url}' is not allowed (SSRF protection)",
            code="SSRF_BLOCKED",
            status_code=400,
        )
