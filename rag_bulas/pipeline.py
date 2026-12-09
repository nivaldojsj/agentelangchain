import tiktoken
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document


MODELO_EMBEDDING = "text-embedding-3-small"
MODELO_CHAT = "gpt-4o-mini"
PRECO_EMBEDDING_USD_POR_MILHAO = 0.02


def criar_vectorstore(
    chunks: list[Document], api_key: str, pasta_persistencia: str
) -> tuple[Chroma, int, float]:
    embeddings = OpenAIEmbeddings(model=MODELO_EMBEDDING, api_key=api_key)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=pasta_persistencia,
    )

    tokenizer = tiktoken.encoding_for_model(MODELO_EMBEDDING)
    tokens_embedding = sum(
        len(tokenizer.encode(chunk.page_content, disallowed_special=()))
        for chunk in chunks
    )
    custo_embedding = tokens_embedding / 1_000_000 * PRECO_EMBEDDING_USD_POR_MILHAO
    return vectorstore, tokens_embedding, custo_embedding


def criar_cadeia_qa(vectorstore: Chroma, api_key: str) -> RetrievalQA:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(
        api_key=api_key,
        model=MODELO_CHAT,
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
