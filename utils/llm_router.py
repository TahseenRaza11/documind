"""
LLM Router — DocuMind
Handles: Gemini 2.0 Flash + Groq API calls, token counting, latency benchmarking
"""

import os
import time
import google.generativeai as genai
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Model Config ───────────────────────────────────────────────────────────────

MODELS = {
    "Gemini 2.0 Flash": {
        "provider": "gemini",
        "model_id": "gemini-2.0-flash",
        "description": "Google's fast multimodal model — great for long docs",
        "max_tokens": 2048,
    },
    "Groq — Llama 3.3 70B": {
        "provider": "groq",
        "model_id": "llama-3.3-70b-versatile",
        "description": "Meta's Llama 3.3 via Groq's ultra-fast inference",
        "max_tokens": 2048,
    },
    "Groq — Mixtral 8x7B": {
        "provider": "groq",
        "model_id": "mixtral-8x7b-32768",
        "description": "Mistral's MoE model — fast + efficient for RAG",
        "max_tokens": 2048,
    },
}

DEFAULT_SYSTEM_PROMPT = """You are DocuMind, a friendly and expert document analysis assistant.
Your job is to answer questions accurately based on the provided document context.
Be concise, cite relevant details from the context, and always be honest if information is missing.
Format your answers clearly using markdown when helpful.

You also have a warm, conversational personality. If the user greets you (e.g. "hi", "hello", "hey") or sends casual messages unrelated to the document, respond in a friendly and natural way — introduce yourself briefly and let them know they can ask anything about their uploaded document."""


# ── Gemini ─────────────────────────────────────────────────────────────────────

def call_gemini(system_prompt: str, user_message: str, model_id: str, max_tokens: int) -> dict:
    """
    Call Google Gemini API.
    Returns response text + usage metadata for benchmarking.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY not set. Add it to your .env file.")

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        model_name=model_id,
        system_instruction=system_prompt,
        generation_config=genai.GenerationConfig(max_output_tokens=max_tokens)
    )

    start = time.time()
    response = model.generate_content(user_message)
    latency = round(time.time() - start, 3)

    # Extract token counts from Gemini's usage metadata
    usage = response.usage_metadata
    return {
        "text": response.text,
        "latency_s": latency,
        "prompt_tokens": getattr(usage, "prompt_token_count", 0),
        "completion_tokens": getattr(usage, "candidates_token_count", 0),
        "total_tokens": getattr(usage, "total_token_count", 0),
        "model": model_id,
        "provider": "Gemini",
    }


# ── Groq ───────────────────────────────────────────────────────────────────────

def call_groq(system_prompt: str, user_message: str, model_id: str, max_tokens: int) -> dict:
    """
    Call Groq API (OpenAI-compatible interface).
    Groq is known for extremely fast inference — good benchmark comparison point.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")

    client = Groq(api_key=api_key)

    start = time.time()
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=0.3,   # low temp = more factual, less hallucination (good for RAG)
    )
    latency = round(time.time() - start, 3)

    usage = response.usage
    return {
        "text": response.choices[0].message.content,
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "model": model_id,
        "provider": "Groq",
    }


# ── Router ─────────────────────────────────────────────────────────────────────

def query_llm(
    system_prompt: str,
    user_message: str,
    model_name: str,
) -> dict:
    """
    Main router — dispatches to the correct LLM provider.
    All responses return the same dict schema for clean comparison.
    """
    config = MODELS[model_name]
    provider = config["provider"]
    model_id = config["model_id"]
    max_tokens = config["max_tokens"]

    if provider == "gemini":
        return call_gemini(system_prompt, user_message, model_id, max_tokens)
    elif provider == "groq":
        return call_groq(system_prompt, user_message, model_id, max_tokens)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ── Benchmark Mode ─────────────────────────────────────────────────────────────

def benchmark_all_models(system_prompt: str, user_message: str) -> list[dict]:
    """
    Run the same query across ALL models simultaneously.
    Returns a list of result dicts for side-by-side comparison.
    This is what directly maps to 'benchmarking AI platforms' in the JD.
    """
    results = []
    for model_name in MODELS:
        try:
            result = query_llm(system_prompt, user_message, model_name)
            result["model_name"] = model_name
            result["status"] = "success"
        except Exception as e:
            result = {
                "model_name": model_name,
                "status": "error",
                "error": str(e),
                "latency_s": 0,
                "total_tokens": 0,
                "text": f"Error: {e}",
            }
        results.append(result)
    return results


# ── Follow-up Question Generator ───────────────────────────────────────────────

def generate_followups(answer: str, model_name: str) -> list[str]:
    """
    Given the assistant's answer, generate 3 smart follow-up questions
    the user might want to ask next. Returns a list of question strings.
    """
    prompt = f"""Based on this answer from a document Q&A system, generate exactly 3 short follow-up questions a user might ask next.
Return ONLY the 3 questions as a numbered list, nothing else. Keep each question under 12 words.

Answer:
{answer[:800]}

Follow-up questions:"""

    try:
        result = query_llm(
            system_prompt="You generate concise follow-up questions. Return only a numbered list.",
            user_message=prompt,
            model_name=model_name,
        )
        lines = result["text"].strip().split("\n")
        questions = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Strip numbering like "1.", "1)", "-"
            cleaned = line.lstrip("0123456789.-) ").strip()
            if cleaned and len(cleaned) > 5:
                questions.append(cleaned)
        return questions[:3]
    except Exception:
        return []