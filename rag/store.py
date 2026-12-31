"""Save and search vectors in Pinecone."""
import copy

from pinecone import Pinecone, SchemaBuilder

NAMESPACE = "library"
FIELD = "embedding"


class Store:
    def __init__(self, api_key: str, index_name: str, dimensions: int):
        pc = Pinecone(api_key=api_key)
        if not pc.indexes.exists(index_name):
            schema = SchemaBuilder().add_dense_vector_field(FIELD, dimension=dimensions, metric="cosine").build()
            # Default deployment is AWS us-east-1, the free plan's region. Waits until ready.
            pc.indexes.create(name=index_name, schema=schema)
        self.index = pc.index(name=index_name)
        self.namespace = NAMESPACE

    def in_namespace(self, namespace: str) -> "Store":
        """The same connection, pointed at another part of the index."""
        other = copy.copy(self)
        other.namespace = namespace
        return other

    def _has_saved_anything(self) -> bool:
        # A namespace does not exist until something has been saved in it.
        return any(ns.name == self.namespace for page in self.index.namespaces.list() for ns in page.namespaces)

    def ids_starting(self, prefix: str) -> list[str]:
        if not self._has_saved_anything():
            return []
        return [record.id for record in self.index.documents.list(namespace=self.namespace, prefix=prefix)]

    def save(self, documents: list[dict]) -> None:
        for start in range(0, len(documents), 50):
            self.index.documents.upsert(namespace=self.namespace, documents=documents[start:start + 50])

    def delete(self, ids: list[str]) -> None:
        for start in range(0, len(ids), 1000):
            self.index.documents.delete(namespace=self.namespace, ids=ids[start:start + 1000])

    def search(self, vector: list[float], top_k: int = 5,
               fields: tuple | list = ("kind", "path", "piece", "text")) -> list[dict]:
        if not self._has_saved_anything():
            return []
        response = self.index.documents.search(
            namespace=self.namespace,
            top_k=top_k,
            score_by=[{"type": "dense_vector", "fields": [FIELD], "values": vector}],
            include_fields=list(fields),
        )
        return [{"score": doc.score, **{f: doc.get(f, "") for f in fields}} for doc in response.matches]
