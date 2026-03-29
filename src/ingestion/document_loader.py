"""
Document Loader — Ingestion Module
Loads PDF, DOCX, TXT, HTML, and Markdown files into Document objects.
Supports directory scanning, deduplication, and graceful error handling.
"""

import os
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


@dataclass
class Document:
    """Represents a loaded document or document chunk."""
    content: str
    metadata: Dict = field(default_factory=dict)
    # metadata keys: source, page, format, chunk_id, file_hash

    def __post_init__(self):
        if "chunk_id" not in self.metadata:
            self.metadata["chunk_id"] = None


class DocumentLoader:
    """
    Loads documents from files and directories.
    Supports PDF, DOCX, TXT, Markdown, and HTML.
    Deduplicates files by content hash.
    """

    def __init__(self):
        self._processed_hashes: Dict[str, str] = {}  # hash → filename
        logger.debug("DocumentLoader initialized")

    # ── File Hash Utilities ───────────────────────────────────────────────────

    def _file_hash(self, path: str) -> str:
        """Compute MD5 hash of file content for deduplication."""
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def _is_duplicate(self, path: str) -> bool:
        """Return True if this file has already been processed."""
        file_hash = self._file_hash(path)
        if file_hash in self._processed_hashes:
            logger.debug(f"Skipping duplicate: {Path(path).name} (same content as {self._processed_hashes[file_hash]})")
            return True
        self._processed_hashes[file_hash] = Path(path).name
        return False

    # ── Loaders ──────────────────────────────────────────────────────────────

    def load_pdf(self, path: str) -> List[Document]:
        """
        Load a PDF file, extracting text page by page.

        Args:
            path: Path to the PDF file

        Returns:
            List of Document objects, one per page (non-empty pages only)
        """
        documents = []
        filename = Path(path).name

        try:
            import PyPDF2
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                num_pages = len(reader.pages)

                for page_num, page in enumerate(reader.pages, start=1):
                    try:
                        text = page.extract_text() or ""
                        text = text.strip()
                        if len(text) < 10:
                            continue  # Skip effectively empty pages

                        doc = Document(
                            content=text,
                            metadata={
                                "source": filename,
                                "page": page_num,
                                "total_pages": num_pages,
                                "format": "pdf",
                                "file_path": path,
                            }
                        )
                        documents.append(doc)
                    except Exception as e:
                        logger.warning(f"Failed to extract page {page_num} from {filename}: {e}")

            logger.debug(f"PDF loaded: {filename} → {len(documents)} pages")

        except ImportError:
            logger.error("PyPDF2 not installed. Run: pip install PyPDF2")
        except Exception as e:
            logger.warning(f"Failed to load PDF {filename}: {e}")

        return documents

    def load_docx(self, path: str) -> List[Document]:
        """
        Load a Word document, extracting paragraphs with heading info.

        Args:
            path: Path to the .docx file

        Returns:
            List of Document objects (one per logical section/block)
        """
        documents = []
        filename = Path(path).name

        try:
            import docx
            doc = docx.Document(path)

            current_section = []
            section_title = ""
            para_index = 0

            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue

                # Detect headings as section breaks
                if para.style.name.startswith("Heading"):
                    if current_section:
                        combined = "\n".join(current_section)
                        documents.append(Document(
                            content=combined,
                            metadata={
                                "source": filename,
                                "page": 1,  # DOCX doesn't have pages until rendered
                                "section": section_title,
                                "format": "docx",
                                "file_path": path,
                                "para_index": para_index,
                            }
                        ))
                        current_section = []
                    section_title = text
                    current_section.append(text)
                else:
                    current_section.append(text)
                para_index += 1

            # Flush remaining content
            if current_section:
                combined = "\n".join(current_section)
                documents.append(Document(
                    content=combined,
                    metadata={
                        "source": filename,
                        "page": 1,
                        "section": section_title,
                        "format": "docx",
                        "file_path": path,
                        "para_index": para_index,
                    }
                ))

            logger.debug(f"DOCX loaded: {filename} → {len(documents)} sections")

        except ImportError:
            logger.error("python-docx not installed. Run: pip install python-docx")
        except Exception as e:
            logger.warning(f"Failed to load DOCX {filename}: {e}")

        return documents

    def load_txt(self, path: str) -> List[Document]:
        """
        Load a plain text file with encoding detection.

        Args:
            path: Path to the .txt file

        Returns:
            List with a single Document containing the full text
        """
        filename = Path(path).name
        text = None

        for encoding in ["utf-8", "latin-1", "cp1252", "ascii"]:
            try:
                with open(path, "r", encoding=encoding) as f:
                    text = f.read().strip()
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if text is None:
            logger.warning(f"Could not decode {filename} with any supported encoding")
            return []

        if not text:
            logger.warning(f"Empty file: {filename}")
            return []

        return [Document(
            content=text,
            metadata={
                "source": filename,
                "page": 1,
                "format": "txt",
                "file_path": path,
            }
        )]

    def load_markdown(self, path: str) -> List[Document]:
        """
        Load a Markdown file, preserving structure.

        Args:
            path: Path to the .md file

        Returns:
            List with a single Document containing the full markdown text
        """
        filename = Path(path).name
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()

            if not text:
                return []

            return [Document(
                content=text,
                metadata={
                    "source": filename,
                    "page": 1,
                    "format": "markdown",
                    "file_path": path,
                }
            )]
        except Exception as e:
            logger.warning(f"Failed to load Markdown {filename}: {e}")
            return []

    def load_html(self, path: str) -> List[Document]:
        """
        Load an HTML file, extracting clean text (scripts/styles removed).

        Args:
            path: Path to the .html file

        Returns:
            List with a single Document containing the cleaned text
        """
        filename = Path(path).name
        try:
            from bs4 import BeautifulSoup

            with open(path, "r", encoding="utf-8") as f:
                raw_html = f.read()

            soup = BeautifulSoup(raw_html, "lxml")

            # Remove scripts and styles
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
            # Collapse multiple blank lines
            import re
            text = re.sub(r"\n{3,}", "\n\n", text).strip()

            if not text:
                return []

            return [Document(
                content=text,
                metadata={
                    "source": filename,
                    "page": 1,
                    "format": "html",
                    "file_path": path,
                }
            )]

        except ImportError:
            logger.error("beautifulsoup4/lxml not installed. Run: pip install beautifulsoup4 lxml")
            return []
        except Exception as e:
            logger.warning(f"Failed to load HTML {filename}: {e}")
            return []

    def load_file(self, path: str) -> List[Document]:
        """
        Load a single file, dispatching to the appropriate loader.

        Args:
            path: Path to the file

        Returns:
            List of Document objects
        """
        ext = Path(path).suffix.lower()
        loaders = {
            ".pdf": self.load_pdf,
            ".docx": self.load_docx,
            ".txt": self.load_txt,
            ".md": self.load_markdown,
            ".html": self.load_html,
            ".htm": self.load_html,
        }

        if ext not in loaders:
            logger.warning(f"Unsupported file format: {ext} ({Path(path).name})")
            return []

        return loaders[ext](path)

    def load_directory(self, dir_path: str, recursive: bool = True) -> List[Document]:
        """
        Recursively load all supported files from a directory.
        Deduplicates files by content hash.

        Args:
            dir_path: Path to the directory
            recursive: Whether to scan subdirectories

        Returns:
            List of all loaded Document objects
        """
        dir_path = Path(dir_path)
        if not dir_path.exists():
            logger.error(f"Directory not found: {dir_path}")
            return []

        pattern = "**/*" if recursive else "*"
        all_files = [
            f for f in dir_path.glob(pattern)
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if not all_files:
            logger.warning(f"No supported files found in {dir_path}")
            logger.info(f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
            return []

        all_documents = []
        total_pages = 0
        loaded_files = 0

        logger.info(f"Found {len(all_files)} file(s) in {dir_path}")

        for file_path in sorted(all_files):
            if self._is_duplicate(str(file_path)):
                continue

            docs = self.load_file(str(file_path))
            if docs:
                all_documents.extend(docs)
                total_pages += len(docs)
                loaded_files += 1
                logger.info(f"  Loaded: {file_path.name} ({len(docs)} page/section(s))")
            else:
                logger.warning(f"  No content extracted from: {file_path.name}")

        logger.info(
            f"Summary: Loaded {len(all_documents)} documents from "
            f"{loaded_files} files ({total_pages} pages total)"
        )
        return all_documents


if __name__ == "__main__":
    """Standalone test — run: python -m src.ingestion.document_loader"""
    logging.basicConfig(level=logging.DEBUG)
    loader = DocumentLoader()

    # Test with the sample docs directory if it exists
    sample_dir = "data/sample_docs"
    if Path(sample_dir).exists() and any(Path(sample_dir).iterdir()):
        docs = loader.load_directory(sample_dir)
        print(f"\nLoaded {len(docs)} document(s)")
        if docs:
            print(f"First doc preview: {docs[0].content[:200]}...")
            print(f"Metadata: {docs[0].metadata}")
    else:
        print(f"No sample docs found at {sample_dir}. Run scripts/download_sample_docs.py first.")
