"""Per-LLM-call telemetry callback. Langfuse remains the full trace backend."""
import os, time, sqlite3
from langchain_core.callbacks import BaseCallbackHandler
from src.config import get_settings

class LLMUsageHandler(BaseCallbackHandler):
    def __init__(self):
        self.nodes = {}
        self.started = {}

    def on_chain_start(self, serialized, inputs, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        inherited = self.nodes.get(str(parent_run_id), "workflow") if parent_run_id else "workflow"
        node = (metadata or {}).get("langgraph_node") or inherited
        self.nodes[str(run_id)] = str(node)

    def _start(self, run_id):
        self.started[str(run_id)] = time.perf_counter()

    def on_llm_start(self, serialized, prompts, run_id, parent_run_id=None, **kwargs):
        self._start(run_id)

    def on_chat_model_start(self, serialized, messages, run_id, parent_run_id=None, **kwargs):
        self._start(run_id)

    def on_llm_end(self, response, run_id, parent_run_id=None, **kwargs):
        elapsed = time.perf_counter() - self.started.pop(str(run_id), time.perf_counter())
        node = self.nodes.get(str(parent_run_id), "unattributed")
        usage = (getattr(response, "llm_output", None) or {}).get("token_usage", {})
        if not usage:
            try:
                usage = response.generations[0][0].message.usage_metadata or {}
            except Exception:
                usage = {}
        prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        if get_settings().llm_provider == "openai":
            input_rate = float(os.getenv("OPENAI_INPUT_COST_PER_1M", "0") or 0)
            output_rate = float(os.getenv("OPENAI_OUTPUT_COST_PER_1M", "0") or 0)
            cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000 if input_rate or output_rate else None
        else:
            cost = None
        path = get_settings().database_file
        with sqlite3.connect(path) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS llm_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                node TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, latency_seconds REAL, cost_usd REAL
            )""")
            conn.execute("INSERT INTO llm_usage(node,prompt_tokens,completion_tokens,latency_seconds,cost_usd) VALUES(?,?,?,?,?)", (node,prompt_tokens,completion_tokens,elapsed,cost))
