"""Step rewards remain as router hints; the variant search they once drove is gone."""
import unittest

from rsi.step_reward import step_reward_config


class StepRewardConfigTest(unittest.TestCase):
    def test_only_max_steps_is_configurable_and_search_keys_are_rejected(self):
        self.assertEqual(step_reward_config({}), {"max_steps": 2})
        self.assertEqual(step_reward_config({"step_rewards": {"max_steps": 4}}), {"max_steps": 4})
        self.assertIsNone(step_reward_config({"step_rewards": False}))
        with self.assertRaisesRegex(ValueError, "no longer searches"):
            step_reward_config({"step_rewards": {"always": True}})
        for bad in ("on", {"max_steps": 0}, {"max_steps": 7}, {"n": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                step_reward_config({"step_rewards": bad})


if __name__ == "__main__":
    unittest.main()
