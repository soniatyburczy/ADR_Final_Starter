"""Minimal Ollama client with JSON parsing that survives the usual local-model damage."""
import json
import os
import re

import requests

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def chat(prompt, model, system=None, temperature=0.0, num_predict=800, num_ctx=8192, timeout=300):
    """One chat call; returns the reply text. Thinking is off: for extraction it costs time and can eat the whole
    output budget, leaving an empty reply."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    r = requests.post(f"{HOST}/api/chat", timeout=timeout, json={
        "model": model, "messages": msgs, "stream": False, "think": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": num_ctx, "think": False}})
    r.raise_for_status()
    return r.json()["message"]["content"]


def parse_json(text):
    """First JSON object in a reply, after removing think blocks, code fences and trailing commas. None if hopeless."""
    t = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None
    t = re.sub(r",\s*([}\]])", r"\1", t[a:b + 1])
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None
