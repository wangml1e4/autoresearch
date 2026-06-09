import unittest

from harness.heartbeat import HeartbeatController


class HeartbeatControllerTests(unittest.TestCase):
    def test_triggers_on_new_best(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=1,
            decision="keep",
            is_new_best=True,
            consecutive_discards=0,
        )

        self.assertEqual(reasons, ["new_best"])

    def test_triggers_on_crash(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=2,
            decision="crash",
            is_new_best=False,
            consecutive_discards=0,
        )

        self.assertEqual(reasons, ["crash"])

    def test_triggers_on_periodic_interval(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=5,
            decision="discard",
            is_new_best=False,
            consecutive_discards=1,
        )

        self.assertEqual(reasons, ["periodic"])

    def test_triggers_on_consecutive_discards(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=4,
            decision="discard",
            is_new_best=False,
            consecutive_discards=3,
        )

        self.assertEqual(reasons, ["consecutive_discards"])

    def test_render_summary_uses_structured_sections(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        content = controller.render_summary(
            method="full_harness",
            round_index=5,
            trigger_reasons=["periodic"],
            keep_count=2,
            discard_count=2,
            crash_count=1,
            dedup_rejected_count=1,
            best_val_bpb=0.991,
        ).content

        self.assertIn("Current beliefs:", content)
        self.assertIn("Rejected directions:", content)
        self.assertIn("Open questions:", content)
        self.assertIn("Next priorities:", content)


if __name__ == "__main__":
    unittest.main()
