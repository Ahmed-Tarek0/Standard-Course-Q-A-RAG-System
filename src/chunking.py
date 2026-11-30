"""
Recursive chunking with overlap.

Text is cut on paragraph breaks, then line breaks, sentence ends and spaces,
and the pieces are merged into chunks of at most chunk_size characters. The end
of each chunk is repeated at the start of the next one (the overlap).
"""

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.loaders import Document

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on(text: str, separator: str) -> list[str]:
    """Split text and keep the separator at the end of each piece."""
    if separator == "":
        return list(text)
    pieces = text.split(separator)
    return [p + separator for p in pieces[:-1]] + [pieces[-1]]


def _merge(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Merge pieces into chunks, carrying about `overlap` characters into the next chunk."""
    chunks, current, current_len = [], [], 0
    for piece in pieces:
        if current_len + len(piece) > chunk_size and current:
            chunks.append("".join(current).strip())
            while current and (current_len > overlap or current_len + len(piece) > chunk_size):
                current_len -= len(current[0])
                current.pop(0)
        current.append(piece)
        current_len += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def _small_pieces(text: str, piece_size: int, separators: list[str]) -> list[str]:
    """Cut text into pieces of at most piece_size, trying coarse separators first.

    Joining the pieces gives back the original text.
    """
    if len(text) <= piece_size:
        return [text]
    for i, sep in enumerate(separators):
        if sep == "" or sep in text:
            pieces = []
            for piece in _split_on(text, sep):
                if len(piece) > piece_size and separators[i + 1:]:
                    pieces.extend(_small_pieces(piece, piece_size, separators[i + 1:]))
                else:
                    pieces.append(piece)
            return pieces
    return [text]


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
               separators: list[str] = SEPARATORS) -> list[str]:
    """Split text into chunks of at most chunk_size characters.

    Pieces are merged only once, at the end, so a short paragraph (like a sentence
    that introduces a list) stays in the same chunk as the text after it.
    """
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []
    # Pieces must leave room for the overlap.
    piece_size = max(chunk_size - overlap, 1)
    return _merge(_small_pieces(text, piece_size, separators), chunk_size, overlap)


def chunk_documents(docs: list[Document], chunk_size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> list[Document]:
    """Split all documents. Each chunk keeps its document's metadata."""
    chunks = []
    for doc in docs:
        for i, piece in enumerate(split_text(doc.text, chunk_size, overlap)):
            meta = dict(doc.metadata) | {"chunk_index": i}
            chunks.append(Document(text=piece, metadata=meta))
    return chunks
