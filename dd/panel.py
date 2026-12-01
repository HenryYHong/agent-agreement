"""Blind round, then debate rounds, for a panel of agents on one multiple-choice question.

Round 0 is blind (no agent sees another), so its votes are the pre-debate signal.
"""
import re

from .llm import chat

BLIND = ("Answer this multiple-choice question. Think it through briefly, then end with two lines:\n"
         "Answer: <letter>\nConfidence: <0-100, how sure you are that your answer is right>\n\n{q}")
DEBATE = ("{q}\n\nOther agents answered this question. Their latest answers and reasoning:\n\n{others}\n\n"
          "Your previous answer was {mine}. Reconsider, then end with two lines:\n"
          "Answer: <letter>\nConfidence: <0-100>")


def format_question(question, options):
    letters = "ABCDEFGHIJ"[:len(options)]
    return question + "\n\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, options))


def parse(text, n_options):
    letters = "ABCDEFGHIJ"[:n_options]
    ans = re.findall(rf"Answer[:*\s]*\(?([{letters}])\b", text)
    conf = re.findall(r"Confidence[:*\s]*(\d{1,3})", text)
    return (ans[-1] if ans else None), (min(int(conf[-1]), 100) / 100 if conf else None)


def run(question, options, agents, rounds=2, temperature=0.7, reason_chars=600):
    """agents: list of "provider:model" strings, repeats allowed (repeats get separate samples).

    Returns a list of rounds; each round is a list of {agent, answer, confidence, text}.
    """
    q = format_question(question, options)
    samples = {}
    history = []
    for r in range(rounds + 1):
        turn = []
        for i, agent in enumerate(agents):
            sample = samples.setdefault(i, sum(a == agent for a in agents[:i]))
            if r == 0:
                prompt = BLIND.format(q=q)
            else:
                others = "\n\n".join(
                    f"Agent {j + 1}: Answer {prev['answer']}. {prev['text'][-reason_chars:]}"
                    for j, prev in enumerate(history[-1]) if j != i)
                prompt = DEBATE.format(q=q, others=others, mine=history[-1][i]["answer"])
            text = chat(agent, [{"role": "user", "content": prompt}], temperature, sample=sample)
            answer, conf = parse(text, len(options))
            turn.append(dict(agent=agent, answer=answer, confidence=conf, text=text))
        history.append(turn)
    return history
