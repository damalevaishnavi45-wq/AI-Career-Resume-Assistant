MAX_PDF_PAGES = 100
MAX_EXTRACTED_TEXT_CHARS = 200_000
PDF_ROOT_OBJECT_RECOVERY_LIMIT = 1_000


class PDFResourceLimitError(Exception):
    """A fixed-code limit rejection that can be translated to a safe UI message."""

    def __init__(self, code):
        if code not in {"page_limit", "text_limit", "complexity_limit"}:
            code = "complexity_limit"
        self.code = code
        super().__init__(code)


def extract_text_from_pdf(file_path):
    """Read text from a PDF file and return it as one string.

    The PDF library import is performed lazily so the app can be checked
    in environments where `pypdf` is not installed. Ordinary parse failures
    return an empty string; explicit resource-limit failures use a fixed code.
    """
    try:
        from pypdf import PdfReader
    except Exception:
        return ""

    try:
        # Open the file as a binary stream and pass the stream to PdfReader.
        # This is slightly more robust across platforms and file paths
        # than passing the path string directly to PdfReader.
        pages_text = []
        total_chars = 0
        with open(file_path, "rb") as fh:
            reader = PdfReader(
                fh,
                strict=False,
                root_object_recovery_limit=PDF_ROOT_OBJECT_RECOVERY_LIMIT,
            )
            for page_number, page in enumerate(reader.pages, start=1):
                if page_number > MAX_PDF_PAGES:
                    raise PDFResourceLimitError("page_limit")

                page_chars = 0
                separator_chars = 2 if pages_text else 0

                def check_text_fragment(text, *_):
                    nonlocal page_chars
                    if not isinstance(text, str):
                        return
                    page_chars += len(text)
                    if total_chars + separator_chars + page_chars > MAX_EXTRACTED_TEXT_CHARS:
                        raise PDFResourceLimitError("text_limit")

                try:
                    text = page.extract_text(visitor_text=check_text_fragment)
                except PDFResourceLimitError:
                    raise
                except (MemoryError, RecursionError):
                    raise PDFResourceLimitError("complexity_limit") from None
                except Exception:
                    text = None
                if isinstance(text, str) and text:
                    next_total = total_chars + separator_chars + len(text)
                    if next_total > MAX_EXTRACTED_TEXT_CHARS:
                        raise PDFResourceLimitError("text_limit")
                    pages_text.append(text)
                    total_chars = next_total

        return "\n\n".join(pages_text)
    except PDFResourceLimitError:
        raise
    except (MemoryError, RecursionError):
        raise PDFResourceLimitError("complexity_limit") from None
    except Exception:
        return ""

