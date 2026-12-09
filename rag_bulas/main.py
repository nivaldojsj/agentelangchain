import os

from langchain_community.callbacks import get_openai_callback

from rag_bulas.documentos import (
    PASTA_PROJETO,
    carregar_documentos,
    dividir_documentos,
)
from rag_bulas.pipeline import criar_cadeia_qa, criar_vectorstore


PERGUNTAS = (
    "Quais são as contraindicações da dipirona?",
    "Qual é a posologia recomendada do paracetamol para adultos?",
)


def _imprimir_resposta(pergunta: str, resposta: dict) -> None:
    print(f"\nPergunta: {pergunta}")
    print(f"\nResposta do agente:\n{resposta['result']}")
    print("\nTrechos utilizados como contexto:")

    for i, doc in enumerate(resposta["source_documents"], start=1):
        print(f"\n--- Trecho {i} ---")
        print(f"Medicamento: {doc.metadata.get('medicamento', 'N/A')}")
        print(f"Categoria: {doc.metadata.get('categoria', 'N/A')}")
        print(
            f"Documento: {doc.metadata.get('source', 'Documento desconhecido')}"
        )
        print(f"Página: {doc.metadata.get('page', 'N/A')}")
        print(f"\n{doc.page_content}")
        print("=" * 50)


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Defina a variável de ambiente OPENAI_API_KEY antes de executar."
        )

    documentos = carregar_documentos()
    chunks = dividir_documentos(documentos)
    if not chunks:
        raise ValueError("Nenhum conteúdo foi extraído dos PDFs.")

    caminho_chroma = str(PASTA_PROJETO / "chroma_bulas")
    vectorstore, tokens_embedding, custo_embedding = criar_vectorstore(
        chunks,
        api_key,
        caminho_chroma,
    )
    qa_chain = criar_cadeia_qa(vectorstore, api_key)

    with get_openai_callback() as uso_modelo:
        for pergunta in PERGUNTAS:
            resposta = qa_chain.invoke({"query": pergunta})
            _imprimir_resposta(pergunta, resposta)

    print("\n--- Uso estimado da API ---")
    print(f"Embeddings: {tokens_embedding} tokens")
    print(f"Custo dos embeddings: US$ {custo_embedding:.8f}")
    print(f"Tokens de entrada do chat: {uso_modelo.prompt_tokens}")
    print(f"Tokens de saída do chat: {uso_modelo.completion_tokens}")
    print(f"Custo do chat: US$ {uso_modelo.total_cost:.8f}")
    print(
        "Custo total estimado: "
        f"US$ {custo_embedding + uso_modelo.total_cost:.8f}"
    )
    print(
        "\nObservação: o custo dos embeddings usa a tarifa de "
        "US$ 0.02 por 1 milhão de tokens. Confira a tabela oficial de preços "
        "e o painel de uso da OpenAI para o valor efetivamente cobrado."
    )


if __name__ == "__main__":
    main()
