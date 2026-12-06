from src.utils.llm import ChatClient

SHORT_ANSWER = (
    "Return only a short English answer. Use the name, value, or yes/no as appropriate. "
    "If the answer cannot be determined, return noanswer."
)


def short_answer(client: ChatClient, prompt: str) -> tuple[str, str]:
    answer, model = client.complete(f"{prompt}\n{SHORT_ANSWER}", max_tokens=96)
    if not isinstance(answer, str):
        raise ValueError("Expected a text answer.")
    return answer, model


def answer_question(client: ChatClient, question: str) -> dict:
    answer, model = short_answer(client, f"Answer this question.\nQuestion: {question}")
    return {
        "answer": answer,
        "initial_dag": [],
        "trace": [],
        "full_searches": 0,
        "llm_calls": 1,
        "stop_reason": "direct_answer",
        "unresolved_nodes": [],
        "response_models": [model],
    }
