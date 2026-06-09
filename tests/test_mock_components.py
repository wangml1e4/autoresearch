import unittest

from harness.agent_mock import MockAgent
from harness.methods import get_method
from harness.trainer_mock import MockTrainer


class MockComponentTests(unittest.TestCase):
    def test_mock_agent_returns_repeatable_cosine_proposals(self):
        agent = MockAgent()
        method = get_method("baseline")

        first = agent.propose(index=0, method=method, related_memory=[])
        repeat = agent.propose(index=3, method=method, related_memory=[])

        self.assertEqual(first.signature.to_key(), repeat.signature.to_key())
        self.assertEqual(first.signature.mechanism, "cosine_lr_decay")

    def test_mock_agent_mentions_memory_when_enabled(self):
        agent = MockAgent()
        method = get_method("memory")
        memory_item = object()

        proposal = agent.propose(index=1, method=method, related_memory=[memory_item])

        self.assertIn("Retrieved 1 memory item", proposal.rationale)

    def test_mock_trainer_marks_improvement_as_keep(self):
        agent = MockAgent()
        trainer = MockTrainer()
        proposal = agent.propose(index=0, method=get_method("baseline"), related_memory=[])

        result = trainer.run(proposal, experiment_id="dry001", best_val_bpb=1.0)

        self.assertEqual(result.status, "keep")
        self.assertLess(result.val_bpb, 1.0)

    def test_mock_trainer_marks_known_dropout_as_crash(self):
        agent = MockAgent()
        trainer = MockTrainer()
        proposal = agent.propose(index=2, method=get_method("baseline"), related_memory=[])

        result = trainer.run(proposal, experiment_id="dry003", best_val_bpb=0.995)

        self.assertEqual(result.status, "crash")
        self.assertEqual(result.val_bpb, 0.0)
        self.assertEqual(result.failure_reason, "mock dropout instability")


if __name__ == "__main__":
    unittest.main()
