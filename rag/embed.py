"""Turn text, pictures, PDF pages and videos into vectors with Gemini."""
import time

from google import genai
from google.genai import errors, types

RETRY_CODES = {429, 500, 503}


def with_retry(call):
    """Run a Gemini call, waiting and trying again when it is busy or rate limited."""
    for attempt in range(5):
        try:
            return call()
        except errors.APIError as error:
            if error.code not in RETRY_CODES or attempt == 4:
                raise
            time.sleep(2 ** (attempt + 1))


class Embedder:
    def __init__(self, api_key: str, model: str, dimensions: int):
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dimensions = dimensions

    def _embed(self, content) -> list[float]:
        result = with_retry(lambda: self.client.models.embed_content(
            model=self.model,
            contents=[content],
            config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
        ))
        return list(result.embeddings[0].values)

    def document(self, title: str, text: str) -> list[float]:
        return self._embed(f"title: {title} | text: {text}")

    def media(self, data: bytes, mime_type: str) -> list[float]:
        """A picture, a one-page PDF or a short video."""
        return self._embed(types.Part.from_bytes(data=data, mime_type=mime_type))

    def query(self, question: str) -> list[float]:
        return self._embed(f"task: search result | query: {question}")
