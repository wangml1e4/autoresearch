import unittest

from harness.dedup import DedupStore
from harness.schemas import ExperimentSignature


def signature(target, mechanism, operation, params=None):
    return ExperimentSignature(
        target=target,
        mechanism=mechanism,
        operation=operation,
        params=params or {},
        tags=[target, mechanism],
    )


class DedupStoreTests(unittest.TestCase):
    def test_exact_duplicate_is_rejected(self):
        store = DedupStore(reject_near_duplicates=True)
        original = signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1})
        store.record(original)

        verdict = store.classify(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1}))

        self.assertEqual(verdict.label, "exact_duplicate")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.related_to, original.to_key())

    def test_near_duplicate_can_be_rejected(self):
        store = DedupStore(reject_near_duplicates=True)
        original = signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1})
        store.record(original)

        verdict = store.classify(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.15}))

        self.assertEqual(verdict.label, "near_duplicate")
        self.assertFalse(verdict.allowed)

    def test_related_signature_is_allowed(self):
        store = DedupStore(reject_near_duplicates=True)
        store.record(signature("model", "depth_scaling", "increase_depth", {"layers_delta": 2}))

        verdict = store.classify(signature("model", "depth_scaling", "reduce_depth", {"layers_delta": -1}))

        self.assertEqual(verdict.label, "related")
        self.assertTrue(verdict.allowed)

    def test_novel_signature_is_allowed(self):
        store = DedupStore(reject_near_duplicates=True)
        store.record(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1}))

        verdict = store.classify(signature("attention", "local_attention", "simplify_pattern", {"pattern": "all_L"}))

        self.assertEqual(verdict.label, "novel")
        self.assertTrue(verdict.allowed)


if __name__ == "__main__":
    unittest.main()
