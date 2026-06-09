import unittest

from harness.proposal_schema import ProposalSchemaError, parse_proposal_content


class ProposalSchemaTests(unittest.TestCase):
    def test_valid_json_content_becomes_proposal(self):
        proposal = parse_proposal_content(
            """
            {
              "title": "Tune Adam beta2",
              "rationale": "Adapt faster in a short run.",
              "signature": {
                "target": "optimizer",
                "mechanism": "adam_beta2",
                "operation": "tune_beta2",
                "params": {"beta2": 0.95}
              },
              "tags": ["optimizer", "adamw"],
              "patch_intent": "Set AdamW beta2 to 0.95."
            }
            """,
            proposal_id="p001",
        )

        self.assertEqual(proposal.title, "Tune Adam beta2")
        self.assertEqual(proposal.signature.target, "optimizer")
        self.assertEqual(proposal.signature.params["beta2"], 0.95)
        self.assertEqual(proposal.signature.tags, ["optimizer", "adamw"])
        self.assertEqual(proposal.diff_summary, "Set AdamW beta2 to 0.95.")

    def test_markdown_fenced_json_is_accepted(self):
        proposal = parse_proposal_content(
            """```json
            {
              "title": "Add cosine schedule",
              "rationale": "Reduce late optimizer noise.",
              "signature": {
                "target": "optimizer",
                "mechanism": "cosine_lr_decay",
                "operation": "add_schedule",
                "params": {"min_lr_ratio": 0.1}
              },
              "tags": ["optimizer"],
              "patch_intent": "Add cosine LR decay."
            }
            ```""",
            proposal_id="p002",
        )

        self.assertEqual(proposal.proposal_id, "p002")
        self.assertEqual(proposal.signature.mechanism, "cosine_lr_decay")

    def test_missing_patch_intent_is_rejected(self):
        with self.assertRaisesRegex(ProposalSchemaError, "patch_intent"):
            parse_proposal_content(
                """
                {
                  "title": "Missing patch intent",
                  "rationale": "Bad proposal.",
                  "signature": {
                    "target": "optimizer",
                    "mechanism": "warmup",
                    "operation": "increase_warmup_steps",
                    "params": {"steps": 200}
                  },
                  "tags": ["optimizer"]
                }
                """,
                proposal_id="p003",
            )

    def test_malformed_json_is_rejected(self):
        with self.assertRaises(ProposalSchemaError):
            parse_proposal_content("{not valid json", proposal_id="p004")


if __name__ == "__main__":
    unittest.main()
