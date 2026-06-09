import json
import os
import tempfile
import unittest
from pathlib import Path

from harness.agent_deepseek import DeepSeekAgent
from harness.llm_client import DeepSeekClient, LLMClientError, LLMResponse, MissingDeepSeekAPIKey
from harness.methods import get_method
from harness.schemas import ExperimentSignature, Proposal


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []
        self.response_formats = []

    def chat(self, messages, response_format={"type": "json_object"}):
        self.messages.append(messages)
        self.response_formats.append(response_format)
        return self.responses.pop(0)


def response(content, prompt_tokens=10, completion_tokens=5):
    return LLMResponse(
        content=content,
        model="deepseek-v4-flash",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        latency_ms=12.5,
        cost_estimate_usd=0.001,
        raw={"choices": [{"message": {"content": content}}]},
    )


class DeepSeekClientTests(unittest.TestCase):
    def test_from_env_requires_api_key(self):
        env = dict(os.environ)
        env.pop("DEEPSEEK_API_KEY", None)

        with self.assertRaises(MissingDeepSeekAPIKey):
            DeepSeekClient.from_env(env=env)

    def test_chat_uses_openai_compatible_payload_and_usage(self):
        captured = {}

        def transport(url, headers, payload, timeout_seconds):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            captured["timeout_seconds"] = timeout_seconds
            return {
                "model": "deepseek-v4-flash",
                "choices": [{"message": {"content": "{\"ok\": true}"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }

        client = DeepSeekClient(
            api_key="key",
            model="deepseek-v4-flash",
            base_url="https://api.deepseek.com",
            transport=transport,
            input_cost_per_mtoken=0.1,
            output_cost_per_mtoken=0.2,
        )

        result = client.chat([{"role": "user", "content": "Return JSON."}])

        self.assertEqual(captured["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer key")
        self.assertEqual(captured["payload"]["model"], "deepseek-v4-flash")
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        self.assertEqual(result.prompt_tokens, 7)
        self.assertEqual(result.completion_tokens, 3)
        self.assertAlmostEqual(result.cost_estimate_usd, 0.0000013)

    def test_chat_can_omit_json_response_format_for_patch_generation(self):
        captured = {}

        def transport(url, headers, payload, timeout_seconds):
            captured["payload"] = payload
            return {
                "model": "deepseek-v4-flash",
                "choices": [{"message": {"content": "--- train.py\n+++ train.py\n"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }

        client = DeepSeekClient(api_key="key", transport=transport)

        client.chat([{"role": "user", "content": "Return a patch."}], response_format=None)

        self.assertNotIn("response_format", captured["payload"])

    def test_chat_wraps_transport_timeout(self):
        def transport(url, headers, payload, timeout_seconds):
            raise TimeoutError("The read operation timed out")

        client = DeepSeekClient(api_key="key", transport=transport)

        with self.assertRaisesRegex(LLMClientError, "timed out"):
            client.chat([{"role": "user", "content": "Return JSON."}], response_format=None)


class DeepSeekAgentTests(unittest.TestCase):
    def test_agent_retries_until_proposal_json_is_valid(self):
        valid = json.dumps(
            {
                "title": "Tune Adam beta2",
                "rationale": "Adapt faster in a short run.",
                "signature": {
                    "target": "optimizer",
                    "mechanism": "adam_beta2",
                    "operation": "tune_beta2",
                    "params": {"beta2": 0.95},
                },
                "tags": ["optimizer", "adamw"],
                "patch_intent": "Set AdamW beta2 to 0.95.",
            }
        )
        client = FakeLLMClient([response("{bad json"), response(valid, prompt_tokens=11, completion_tokens=6)])
        agent = DeepSeekAgent(client=client, max_schema_retries=2)

        proposal = agent.propose(index=0, method=get_method("baseline"), related_memory=[])

        self.assertEqual(proposal.title, "Tune Adam beta2")
        self.assertEqual(len(client.messages), 2)
        self.assertEqual(agent.last_metadata["attempts"], 2)
        self.assertEqual(agent.last_metadata["usage"]["prompt_tokens"], 21)
        self.assertEqual(agent.last_metadata["usage"]["completion_tokens"], 11)
        self.assertEqual(agent.last_metadata["usage"]["total_tokens"], 32)
        self.assertEqual(agent.last_metadata["cost_estimate_usd"], 0.002)

    def test_agent_includes_memory_context_in_prompt(self):
        valid = json.dumps(
            {
                "title": "Add cosine schedule",
                "rationale": "Use a related prior result.",
                "signature": {
                    "target": "optimizer",
                    "mechanism": "cosine_lr_decay",
                    "operation": "add_schedule",
                    "params": {"min_lr_ratio": 0.1},
                },
                "tags": ["optimizer"],
                "patch_intent": "Add cosine LR decay.",
            }
        )
        client = FakeLLMClient([response(valid)])
        agent = DeepSeekAgent(client=client, max_schema_retries=1)
        memory_item = {"experiment_id": "dry001", "decision": "keep", "tags": ["optimizer"]}

        agent.propose(index=0, method=get_method("memory"), related_memory=[memory_item])

        prompt = client.messages[0][1]["content"]
        self.assertIn("dry001", prompt)
        self.assertIn("+Memory", prompt)

    def test_agent_includes_heartbeat_context_in_prompt(self):
        valid = json.dumps(
            {
                "title": "Use heartbeat context",
                "rationale": "Use harness summary.",
                "signature": {
                    "target": "optimizer",
                    "mechanism": "heartbeat_context",
                    "operation": "avoid_rejected",
                    "params": {"source": "heartbeat"},
                },
                "tags": ["heartbeat"],
                "patch_intent": "Use the heartbeat summary to avoid rejected directions.",
            }
        )
        client = FakeLLMClient([response(valid)])
        agent = DeepSeekAgent(client=client, max_schema_retries=1)

        agent.propose(
            index=0,
            method=get_method("heartbeat"),
            related_memory=[{"heartbeat_summary": "Avoid signatures that crashed before training."}],
        )

        prompt = client.messages[0][1]["content"]
        self.assertIn("Heartbeat", prompt)
        self.assertIn("Avoid signatures that crashed before training.", prompt)

    def test_agent_generates_unified_diff_from_patch_intent(self):
        patch = """```diff
--- train.py
+++ train.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
```"""
        client = FakeLLMClient([response(patch, prompt_tokens=20, completion_tokens=12)])
        agent = DeepSeekAgent(client=client, max_schema_retries=1)
        signature = ExperimentSignature(
            target="train.py",
            mechanism="constant_update",
            operation="replace",
            params={"value": 2},
            tags=["test"],
        )
        proposal = Proposal(
            proposal_id="p001",
            title="Update value",
            rationale="Exercise patch generation.",
            signature=signature,
            diff_summary="Change VALUE from 1 to 2.",
        )
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")

            diff = agent.generate_patch(proposal, workspace)

        self.assertEqual(diff, "--- train.py\n+++ train.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n")
        self.assertIsNone(client.response_formats[0])
        self.assertEqual(agent.last_patch_metadata["usage"]["total_tokens"], 32)
        prompt_text = client.messages[0][1]["content"]
        self.assertIn("Change VALUE from 1 to 2.", prompt_text)
        self.assertIn("Only modify train.py", prompt_text)

    def test_agent_repairs_unified_diff_with_failure_feedback(self):
        patch = """--- train.py
+++ train.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
        client = FakeLLMClient([response(patch, prompt_tokens=30, completion_tokens=12)])
        agent = DeepSeekAgent(client=client, max_schema_retries=1)
        signature = ExperimentSignature(
            target="train.py",
            mechanism="constant_update",
            operation="replace",
            params={"value": 2},
            tags=["test"],
        )
        proposal = Proposal(
            proposal_id="p001",
            title="Update value",
            rationale="Exercise patch repair.",
            signature=signature,
            diff_summary="Change VALUE from 1 to 2.",
        )
        failed_patch = "--- prepare.py\n+++ prepare.py\n@@ -1 +1 @@\n-a\n+b\n"
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")

            diff = agent.repair_patch(
                proposal=proposal,
                workspace=workspace,
                failed_patch=failed_patch,
                failure_message="patch may modify only train.py",
            )

        self.assertEqual(diff, patch)
        self.assertIsNone(client.response_formats[0])
        self.assertEqual(agent.last_patch_metadata["usage"]["total_tokens"], 42)
        prompt_text = client.messages[0][1]["content"]
        self.assertIn("patch may modify only train.py", prompt_text)
        self.assertIn(failed_patch, prompt_text)
        self.assertIn("Current train.py", prompt_text)


if __name__ == "__main__":
    unittest.main()
