from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_DOCUMENTOS = PASTA_PROJETO / "documentos"
ARQUIVOS_PDF = ("dipirona.pdf", "paracetamol.pdf")


def carregar_documentos() -> list[Document]:
    documentos = []

    for nome_arquivo in ARQUIVOS_PDF:
        caminho = PASTA_DOCUMENTOS / nome_arquivo
        if not caminho.is_file():
            raise FileNotFoundError(f"PDF nao encontrado: {caminho}")

        docs = PyPDFLoader(str(caminho)).load()
        for doc in docs:
            doc.metadata["medicamento"] = caminho.stem
        documentos.extend(docs)

    return documentos


def _categorizar(texto: str) -> str:
    texto = texto.lower()
    categorias = (
        (("identificação do medicamento", "composição"), "identificacao"),
        (
            ("contraindicação", "contraindicações", "quando não devo usar"),
            "contraindicacao",
        ),
        (
            ("indicação", "indicações", "para que este medicamento é indicado"),
            "indicacao",
        ),
        (
            (
                "advertência",
                "advertências",
                "precaução",
                "precauções",
                "o que devo saber antes de usar",
            ),
            "advertencias_precaucoes",
        ),
        (("interação", "interações medicamentosas"), "interacoes"),
        (("dose", "posologia", "como devo usar"), "posologia_modo_uso"),
        (("reações adversas", "quais os males"), "reacoes_adversas"),
        (
            ("como este medicamento funciona", "mecanismo de ação"),
            "como_funciona",
        ),
        (
            ("onde, como e por quanto tempo posso guardar", "armazenar"),
            "armazenamento",
        ),
        (("quantidade maior do que a indicada", "superdosagem"), "superdosagem"),
    )

    for termos, categoria in categorias:
        if any(termo in texto for termo in termos):
            return categoria
    return "geral"


def dividir_documentos(documentos: list[Document]) -> list[Document]:
    divisor = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)
    chunks = divisor.split_documents(documentos)
    for chunk in chunks:
        chunk.metadata["categoria"] = _categorizar(chunk.page_content)
    return chunks
