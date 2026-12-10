"""Prompt templates. The same instructions are used in every condition; only the
passages block changes. The yes/no instruction is added only to questions that are
phrased as yes/no questions: small models otherwise answer "No" to ordinary questions."""

SYSTEM = ("You are a question answering assistant. Reply with only the final answer: "
          "a short phrase of a few words, with no explanation.")

YESNO_START = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had",
               "will", "would", "should"}


def is_yesno(question: str) -> bool:
    words = question.strip().lower().split()
    return bool(words) and words[0] in YESNO_START


def rules(question: str) -> str:
    if is_yesno(question):
        return "Answer with yes or no only."
    return ("Answer with a short phrase only, such as a name, place, date or number. "
            "Do not say that you do not know: if you are not sure, give your best guess.")


def user_message(item) -> str:
    q = item["question"]
    if item["passages"]:
        ctx = "\n\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(item["passages"]))
        return (f"Use the passages below and your own knowledge to answer the question.\n\n"
                f"{ctx}\n\nQuestion: {q}\n{rules(q)}")
    return f"Question: {q}\n{rules(q)}"


def render_prompt(tokenizer, item) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(item)}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        # some chat templates do not accept a system role
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + user_message(item)}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
