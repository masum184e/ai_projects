import re
import time
import groq

from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer

class Neo4jGraphStore:

    def __init__(
        self,
        llm=None,
        uri: str = "bolt://localhost:7687",
        username: str = "neo4j",
        password: str = "password123",
        database: str = "neo4j",
        batch_size: int = 5, 
        batch_pause: float = 10.0
    ):
        if llm is None:
            raise ValueError("LLM model is required.")

        self.llm = llm
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database

        self.batch_size = batch_size
        self.batch_pause = batch_pause

        self.db = Neo4jGraph(
            url=self.uri,
            username=self.username,
            password=self.password,
            database=self.database,
        )

        # Natural language -> graph extraction
        # self.transformer = LLMGraphTransformer(llm=self.llm)
        self.transformer = LLMGraphTransformer(
            llm=self.llm,
            allowed_nodes=["University", "Department", "Program", "Course", "Person", "Location", "Internship"],
            allowed_relationships=["HAS_DEPARTMENT", "OFFERS_PROGRAM", "HAS_COURSE", "LOCATED_IN", "HEADED_BY", "HAS_INTERNSHIP"],
            node_properties=["credits"],
            relationship_properties=False,
        )

    def _extract(self, doc, retries: int = 2):
        for attempt in range(retries + 1):
            try:
                return self.transformer.convert_to_graph_documents([doc])
            except groq.BadRequestError as e:
                print(f"[{doc.id}] attempt {attempt + 1} failed: {str(e)[:120]}")
                time.sleep(2)
        return None

    def add_document(self, document: Document):
        if document.id is None:
            raise ValueError("Document ID is required.")
        self.add_documents([document])

    def add_documents(self, documents: list[Document]):
        if not documents:
            return
        if any(doc.id is None for doc in documents):
            raise ValueError("All documents must have IDs.")
        ids = [str(doc.id) for doc in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate document IDs found.")

        failed = []
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            graph_docs = []
            for doc in batch:
                result = self._extract(doc)
                if result is None:
                    failed.append(doc.id)
                else:
                    graph_docs.extend(result)
            if graph_docs:
                self.db.add_graph_documents(
                    graph_docs, include_source=True, baseEntityLabel=True
                )

        self.db.refresh_schema()
        if failed:
            print(f"{len(failed)} chunks failed extraction: {failed}")

    
    def similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 5,
    ) -> str:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        from langchain_neo4j import GraphCypherQAChain

        self.db.refresh_schema()
        chain = GraphCypherQAChain.from_llm(
            llm=self.llm,
            graph=self.db,
            validate_cypher=True,
            allow_dangerous_requests=True,
            verbose=True,  # shows the generated Cypher and returned rows
        )

        return chain.invoke({"query": query})["result"]

    def count(self) -> int:
        """Return the total number of nodes in the Neo4j database."""
        query = """
        MATCH (n)
        RETURN count(n) AS total
        """
        result = self.db.query(query)
        return result[0]["total"] if result else 0