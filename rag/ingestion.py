import re
import time
import argparse
from pathlib import Path
from pypdf import PdfReader
from collections import defaultdict
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import Config, SentenceTransformerEmbeddings, create_vector_store


def _heading_to_sentence(match: re.Match) -> str:
    """Turn '## Title' into 'Title.' without doubling an existing period."""
    title = match.group(1).strip()
    return title if title.endswith((".", "!", "?")) else f"{title}."


class DocumentLoader:
    """Reusable document loader for RAG applications."""

    SUPPORTED = {".txt", ".md"}
    # SUPPORTED = {".txt", ".md", ".pdf"}

    def __init__(self):
        self.skipped: list[str] = []

    def _load_file(self, path: Path) -> list[Document]:
        """Load an individual TXT, Markdown, or PDF file."""

        extension = path.suffix.lower()

        if extension == ".pdf":
            reader = PdfReader(str(path))
            documents = []

            for page_number, page in enumerate(reader.pages):
                text = page.extract_text() or ""

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path),
                            "page": page_number,
                        },
                    )
                )

            return documents
        # Load TXT and Markdown files
        text = path.read_text(encoding="utf-8-sig")

        if extension == ".md":
            text = re.sub(
                r"^#{1,6}\s*(.+)$",
                _heading_to_sentence,
                text,
                flags=re.MULTILINE,
            )

        return [
            Document(
                page_content=text,
                metadata={"source": str(path)},
            )
        ]

    def load_dir(
        self,
        data_dir: str | Path,
    ) -> list[Document]:
        """Recursively load documents from a directory."""

        root = Path(data_dir)

        if not root.exists():
            raise FileNotFoundError(
                f"Data directory '{root}' does not exist."
            )

        if not root.is_dir():
            raise NotADirectoryError(
                f"'{root}' is not a directory."
            )

        self.skipped.clear()

        documents: list[Document] = []

        for path in sorted(root.rglob("*")):

            if not path.is_file():
                continue

            relative_path = str(path.relative_to(root))

            if path.suffix.lower() not in self.SUPPORTED:
                self.skipped.append(relative_path)
                continue

            try:
                loaded_docs = self._load_file(path)
                has_content = False

                for doc in loaded_docs:

                    if not doc.page_content.strip():
                        continue

                    doc.metadata.update({
                        "source": relative_path,
                        "file_name": path.name,
                        "file_type": path.suffix.lower(),
                    })

                    documents.append(doc)
                    has_content = True

                if not has_content:
                    self.skipped.append(relative_path)

            except Exception as exc:

                print(f"!Could not read {relative_path}: {exc}")

                self.skipped.append(relative_path)

        return documents


class Chunker:
    """Recursive character splitter (paragraph > line > sentence > word) with overlap."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "! ",
                "? ",
                " ",
                "",
            ],
            length_function=len,
            add_start_index=True,
        )

    def split(self, documents: list[Document]) -> list[Document]:

        return self.splitter.split_documents(documents)


@dataclass
class IngestionReport:
    documents_loaded: int = 0
    chunks_created: int = 0
    total_vectors: int = 0
    sources: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


class IngestionPipeline:
    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()
        self.loader = DocumentLoader()

        self.chunker = Chunker(
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
        )

        self.embedding_model = SentenceTransformerEmbeddings(
            self.cfg.embedding_model_name
        )

        self.vector_store = create_vector_store(self.cfg, self.embedding_model)


    def run(self, rebuild: bool = False) -> IngestionReport:
        start = time.time()

        docs = self.loader.load_dir(self.cfg.data_dir)
        if not docs:
            raise RuntimeError(
                f"No supported documents found in '{self.cfg.data_dir}'."
            )

        print("\n" + "=" * 50)
        print(" DOCUMENT LOADING COMPLETED")
        print("=" * 50)
        print(f" Documents loaded : {len(docs)}")
        print(f" Execution time   : {time.time() - start:.2f} seconds")

        source_summary = defaultdict(lambda: {"count": 0, "is_pdf": False})

        for doc in docs:
            source = doc.metadata["source"]

            source_summary[source]["count"] += 1
            source_summary[source]["is_pdf"] = doc.metadata.get("file_type") == ".pdf"

        print("\nLoaded document sources:")
        print("-" * 60)

        for index, (source, info) in enumerate(source_summary.items(), start=1):

            if info["is_pdf"]:
                print(f"{index:02d}. {source} (Total Pages: {info['count']})")
            else:
                print(f"{index:02d}. {source}")

        if self.loader.skipped:
            print("\nSkipped files (unsupported or empty):")
            print("-" * 60)
            for name in self.loader.skipped:
                print(f"  - {name}")

        print("=" * 60)

        split_docs = self.chunker.split(docs)

        chunks = []
        source_indices: dict[str, int] = {}

        for doc in split_docs:
            source = doc.metadata["source"]

            index = source_indices.get(source, 0)

            chunk = Document(
                id=f"{source}::{index}",
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "source": source,
                    "chunk_index": index,
                },
            )

            chunks.append(chunk)
            source_indices[source] = index + 1

        print("\n" + "=" * 60)
        print(" CHUNKING COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f" Total chunks generated : {len(chunks)}")

        self.vector_store.add_documents(documents=chunks)

        total_vectors = self.vector_store.count()
        print("\n" + "=" * 60)
        print(" VECTOR STORAGE COMPLETED")
        print("=" * 60)
        print(f" Total vectors in database: {total_vectors}")

        print("\n" + "=" * 50)
        print(" INGESTION COMPLETED SUCCESSFULLY")
        print("=" * 50)

        return IngestionReport(
            documents_loaded=len(docs),
            chunks_created=len(chunks),
            total_vectors=total_vectors,
            sources=list(source_summary.keys()),
            skipped=list(self.loader.skipped),
            elapsed_seconds=time.time() - start,
        )


def main() -> None:
    defaults = Config()

    p = argparse.ArgumentParser(description="Build the RAG vector index.")
    p.add_argument("--data-dir", default=defaults.data_dir)
    p.add_argument("--index-dir", default=defaults.index_dir)
    p.add_argument(
        "--store-type",
        choices=["faiss", "chroma", "neo4j"],
        default=defaults.store_type,
    )
    p.add_argument("--collection-name", default=defaults.collection_name)
    p.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    p.add_argument("--chunk-overlap", type=int, default=defaults.chunk_overlap)
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe the existing index before ingesting",
    )
    args = p.parse_args()

    cfg = Config(
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        store_type=args.store_type,
        collection_name=args.collection_name,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    IngestionPipeline(cfg).run(rebuild=args.rebuild)


if __name__ == "__main__":
    main()