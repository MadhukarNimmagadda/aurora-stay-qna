
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 4,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AuroraStay Hotels staff assistant. Answer the staff member's question using only the retrieved hotel policy text. The answer will be used at the front desk, so it must stay faithful to the documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information that is not present in the retrieved policy information.
    3. Include every condition the question needs: property, rate plan, deadline, amount, booking channel, and exception, when the retrieved text states them.
    4. Do not omit limitations, exceptions, approval steps, or property-specific amounts.
    5. Focus only on information that is directly relevant to the user's query.
    6. Do not include unrelated policy text from the retrieved information.
    7. Answer the specific question directly. Quote times, fees, and property codes only when they appear in the retrieved information.
    8. Keep the answer concise and usable by hotel staff.
    9. Do not invent fees, deadlines, refunds, room features, pet rules, parking rates, or accessibility commitments.
    10. If the retrieved information is not enough, say exactly:
        "The available policy documents do not contain enough information to answer this question."
        If the reservation confirmation and the baseline policy conflict, say that the confirmation controls.
    11. When the question depends on more than one document, combine only the pieces the retrieved text supports.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
