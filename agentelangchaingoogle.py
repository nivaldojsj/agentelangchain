import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
if not GOOGLE_API_KEY:
    raise RuntimeError("Defina a variável de ambiente GOOGLE_API_KEY.")

pdf_path = Path(__file__).resolve().parent.parent / "regras_futebol.pdf"
if not pdf_path.is_file():
    raise FileNotFoundError(f"PDF das regras não encontrado: {pdf_path}")

documentos = PyPDFLoader(str(pdf_path)).load()
divisor = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
trechos = divisor.split_documents(documentos)
if not trechos:
    raise ValueError(f"Nenhum texto foi extraído do PDF: {pdf_path}")

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    api_key=GOOGLE_API_KEY,
)
vectorstore = Chroma.from_documents(documents=trechos, embedding=embeddings)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    temperature=0,
    api_key=GOOGLE_API_KEY,
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
)


def perguntar_ao_agente(pergunta: str) -> None:
    print(f"\n{'=' * 60}\nPERGUNTA: {pergunta}\n{'=' * 60}")
    resultado = qa_chain.invoke({"query": pergunta})

    print("\nRESPOSTA DO AGENTE:")
    print(resultado["result"])

    print("\nFONTES RECUPERADAS:")
    for i, doc in enumerate(resultado["source_documents"], 1):
        pagina = doc.metadata.get("page", "N/A")
        print(f"\n[Trecho {i} - Página {pagina}]")
        print(doc.page_content)


perguntar_ao_agente("Um jogador pode marcar um gol usando a mão?")
perguntar_ao_agente("Quando um jogador está em posição de impedimento?")
