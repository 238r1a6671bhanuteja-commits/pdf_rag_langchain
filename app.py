import os
import tempfile
import uuid

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_qdrant.vectorstores import Qdrant
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from qdrant_client import QdrantClient
from qdrant_client.http import models


class QdrantSearchClient(QdrantClient):
    def search(
        self,
        collection_name: str,
        query_vector,
        query_filter=None,
        search_params=None,
        limit: int = 4,
        offset: int = 0,
        with_payload: bool = True,
        with_vectors: bool = False,
        score_threshold: float | None = None,
        consistency=None,
        **kwargs,
    ):
        if isinstance(query_vector, tuple):
            vector = models.NamedVector(name=query_vector[0], vector=query_vector[1])
        else:
            vector = query_vector

        search_request = models.SearchRequest(
            vector=vector,
            filter=query_filter,
            params=search_params,
            limit=limit,
            offset=offset if offset else None,
            with_payload=with_payload,
            with_vector=with_vectors,
            score_threshold=score_threshold,
        )

        response = self.http.search_api.search_points(
            collection_name=collection_name,
            search_request=search_request,
            consistency=consistency,
            timeout=kwargs.get("timeout", None),
        )

        return response.result or []


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
    )


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.getvalue())
        pdf_path = temp_file.name

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    embedding = get_embeddings()
    sample_embedding = embedding.embed_documents([chunks[0].page_content])
    vector_size = len(sample_embedding[0])

    collection_name = f"pdf_{uuid.uuid4().hex[:8]}"

    client = QdrantSearchClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
    )

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
                on_disk=False,
            ),
        )

    vector_store = Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=embedding,
        distance_strategy="COSINE",
    )

    vector_store.add_documents(chunks)

    return vector_store


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant answering questions about an uploaded PDF.

Instructions:
- Answer only from the provided context.
- If the answer is available, explain it clearly.
- If only partial information exists, answer using the available information.
- Only reply "I couldn't find that information in the uploaded PDF." if the answer is completely absent.
""",
        ),
        (
            "human",
            """
Context:
{context}

Question:
{input}
""",
        ),
    ]
)


def ask_question(question, vector_store):
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6},
    )

    document_chain = create_stuff_documents_chain(
        get_llm(),
        prompt,
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain,
    )

    response = retrieval_chain.invoke(
        {
            "input": question,
        }
    )

    return {
        "answer": response["answer"],
        "sources": response["context"],
    }
