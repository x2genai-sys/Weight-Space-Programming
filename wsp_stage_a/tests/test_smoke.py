import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wsp.serialize import state_to_text, extract_json, parse_written_weights, approx_tokens, n_params
from wsp.nets import mlp_spec, init_mlp
from wsp.mock import oracle_state, mock_write
from wsp.write_tasks import evaluate, spec, TASKS, compact_json


class T(unittest.TestCase):
    def test_roundtrip(self):
        st = init_mlp([2, 8, 1], np.random.default_rng(0))
        txt = "```json\n" + compact_json(st) + "\n```"
        back, err = parse_written_weights(txt, mlp_spec([2, 8, 1]))
        self.assertIsNone(err)
        for k in st:
            np.testing.assert_allclose(back[k], np.round(st[k], 4))

    def test_validation_errors(self):
        _, err = parse_written_weights('```json\n{"W1": [[1,2]]}\n```', mlp_spec([2, 8, 1]))
        self.assertIn("shape", err)
        _, err = parse_written_weights("no json here", mlp_spec([2, 8, 1]))
        self.assertIsNotNone(err)

    def test_oracles(self):
        self.assertGreater(evaluate("xor2d", oracle_state("xor2d"))[0], 0.99)
        self.assertGreater(evaluate("cartpole", oracle_state("cartpole"))[0], 0.95)

    def test_constant_predictor_scores_half(self):
        st = {"W1": np.zeros((12, 2)), "b1": np.zeros(12), "W2": np.zeros((1, 12)), "b2": np.array([-1.0])}
        self.assertAlmostEqual(evaluate("circle2d", st)[0], 0.5, places=2)

    def test_mock_write_parses(self):
        for t in TASKS:
            _, err = parse_written_weights(mock_write(f"TASK: {t}"), spec(t))
            self.assertIsNone(err)

    def test_lenet_text_size(self):  # conv kernel formatting + token budget sanity
        rng = np.random.default_rng(0)
        st = {"conv1.weight": rng.normal(size=(4, 1, 5, 5)), "conv1.bias": rng.normal(size=4),
              "conv2.weight": rng.normal(size=(8, 4, 5, 5)), "conv2.bias": rng.normal(size=8),
              "fc.weight": rng.normal(size=(10, 128)), "fc.bias": rng.normal(size=10)}
        txt = state_to_text(st, 3)
        self.assertEqual(n_params(st), 2202)
        self.assertIn("conv2.weight[out=7, in=3] (5x5 kernel)", txt)
        print(f"\n[info] LeNet-tiny listing ~{approx_tokens(txt)} tokens")


if __name__ == "__main__":
    unittest.main()
