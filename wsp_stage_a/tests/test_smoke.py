import glob, json, os, sys, tempfile, unittest
from unittest import mock
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wsp import write_lenet as lenet
from wsp import write_text as text
from wsp.llm import LLM, Blocked
from wsp.run_a2 import round_stats, run_trial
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

    def test_blocked_reply(self):  # raised, remembered, never re-sent, not scored; old plain-text cache entries too
        reply = "My previous response was stopped by a safety classifier and withheld."
        with tempfile.TemporaryDirectory() as d:
            fake, count = os.path.join(d, "claude"), os.path.join(d, "count")
            with open(fake, "w") as fh:
                fh.write(f"#!/bin/sh\n[ \"$1\" = --version ] && {{ echo 9.9.9; exit 0; }}\ncat >/dev/null\necho x >> {count}\necho '{json.dumps(dict(result=reply, session_id='s'))}'\n")
            os.chmod(fake, 0o755)
            llm = LLM("claude-cli", "sonnet", rpm=0, cache_dir=os.path.join(d, "cache"), claude_bin=fake)
            saved = []
            for _ in range(2):
                curve, recs = run_trial(llm, "xor2d", 3, 0.7, 0, saved.append)
                self.assertTrue(np.isnan(curve).all())
                self.assertEqual([(r["status"], r["score"]) for r in recs], [("blocked", None)])
                self.assertEqual(recs[0]["meta"]["session_id"], "s")
            self.assertEqual(len(saved), 2)
            with open(count) as fh:
                self.assertEqual(len(fh.readlines()), 1)
            (entry,) = glob.glob(os.path.join(d, "cache", "*.json"))
            with open(entry, "w") as fh:
                json.dump(dict(model="sonnet", text=reply), fh)
            with self.assertRaises(Blocked):
                llm.complete(recs[0]["prompt"], temperature=0.7, sample_idx=1)

    def test_reply_after_safety_stop_is_blocked(self):  # the CLI continued and sent weights: still not a result
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "claude")
            out = json.dumps(dict(result=mock_write("TASK: xor2d"), stop_reason="end_turn", safety_stops=1))
            with open(os.path.join(d, "out.json"), "w") as fh:
                fh.write(out)
            with open(fake, "w") as fh:
                fh.write(f"#!/bin/sh\ncat >/dev/null\ncat {d}/out.json\n")
            os.chmod(fake, 0o755)
            llm = LLM("claude-cli", "sonnet", rpm=0, cache_dir=os.path.join(d, "cache"), claude_bin=fake)
            for _ in range(2):  # live call, then from the cache
                with self.assertRaises(Blocked):
                    llm.complete("p")

    def test_round_stats_skips_blocked(self):
        nan = float("nan")
        self.assertEqual(round_stats([[0.5, 0.7], [0.9, nan]]), ([0.7, 0.7], [2, 1]))
        self.assertEqual(round_stats([[nan], [nan]]), ([None], [0]))

    def test_lenet_write_roundtrip(self):
        st = lenet.init_state(np.random.default_rng(0))
        self.assertEqual(n_params(st), 2202)
        back, err = lenet.parse("```json\n" + lenet.compact_json(st, 4) + "\n```")
        self.assertIsNone(err)
        for k in st:
            np.testing.assert_allclose(back[k], np.round(st[k], 4))
        self.assertNotIn("step by step", lenet.base_prompt("lenet_mnist").lower())

    def test_lenet_best_is_chosen_on_feedback_not_test(self):
        scores = iter([(0.3, "d", 0.2), (0.2, "d", 0.9)])
        reply = mock_write("TASK: xor2d")
        llm = mock.Mock()
        llm.complete.return_value = reply
        state = lenet.init_state(np.random.default_rng(0))
        with mock.patch.object(lenet, "parse", return_value=(state, None)), \
                mock.patch.object(lenet, "evaluate", side_effect=lambda *a: next(scores)):
            curve, _ = run_trial(llm, "lenet_mnist", 2, 0.7, 0)
        self.assertEqual(curve, [0.2, 0.2])

    def test_text_head_scoring(self):  # fake T5 features: no download needed
        E = np.eye(3)                                   # "vocabulary" of 3 words in a 3-d state space
        y = np.array([0, 1, 0, 1])
        H = np.array([[3.0, 0, 0], [0, 3.0, 0], [2.0, 0, 0], [0, 2.0, 0]])
        split = (["bad film", "good film", "bad", "good"], y, H, np.zeros(4))
        reply = json.dumps({"negative": {"bias": 0, "words": {"bad": 1, "dreadfulness": 5}},
                            "positive": {"bias": 0, "words": {"good": 1}}})
        state, err = text.parse("text_sst2", f"```json\n{reply}\n```")
        self.assertIsNone(err)
        with mock.patch.object(text, "_data", return_value={"feedback": split, "test": split}), \
                mock.patch.object(text, "_output_matrix", return_value=E), \
                mock.patch.object(text, "token_id", side_effect={"bad": 0, "good": 1}.get):
            score, detail, test = text.evaluate("text_sst2", state)
            self.assertEqual((score, test), (1.0, 1.0))
            self.assertIn("dreadfulness", detail)
            self.assertEqual(text.keyword_accuracy("text_sst2", state), 1.0)

    def test_text_parse_errors(self):
        _, err = text.parse("text_sst2", '```json\n{"negative": {"words": {}}}\n```')
        self.assertIn("positive", err)
        many = {c: {"words": {f"w{i}": 1 for i in range(text.MAX_WORDS + 1)}} for c in ["negative", "positive"]}
        _, err = text.parse("text_sst2", json.dumps(many))
        self.assertIn("at most", err)
        for t in text.TEXT_TASKS:
            self.assertEqual(len(text.DATASETS[t]["classes"]), len(text.DATASETS[t]["label_words"]))
            self.assertIsNone(text.parse(t, mock_write(f"TASK: {t}"))[1])
            self.assertNotIn("step by step", text.base_prompt(t).lower())

    def test_lenet_text_size(self):  # conv kernel formatting + token budget sanity
        rng = np.random.default_rng(0)
        st = {"conv1.weight": rng.normal(size=(4, 1, 5, 5)), "conv1.bias": rng.normal(size=4),
              "conv2.weight": rng.normal(size=(8, 4, 5, 5)), "conv2.bias": rng.normal(size=8),
              "fc.weight": rng.normal(size=(10, 128)), "fc.bias": rng.normal(size=10)}
        txt = state_to_text(st, 3)
        self.assertEqual(n_params(st), 2202)
        self.assertIn("conv2.weight[out=7, in=3] (5x5 kernel)", txt)
        print(f"\n[info] LeNet-tiny listing ~{approx_tokens(txt)} tokens")

    def test_permutation_controls(self):  # C1 keeps the function, C2 keeps every tensor's values but changes the function
        from wsp.run_a1 import neuron_permute, readout_rewire, task_agreement
        from wsp.nets import mlp_forward
        st = init_mlp([2, 16, 16, 1], np.random.default_rng(3))
        X = np.random.default_rng(4).uniform(-1, 1, (300, 2))
        c1 = neuron_permute(st, np.random.default_rng(5))
        np.testing.assert_allclose(mlp_forward(st, X), mlp_forward(c1, X), atol=1e-12)
        c2 = readout_rewire(st, np.random.default_rng(6))
        for k in st:
            np.testing.assert_allclose(np.sort(st[k], axis=None), np.sort(c2[k], axis=None))
        self.assertFalse(np.allclose(mlp_forward(st, X), mlp_forward(c2, X)))
        self.assertEqual(set(task_agreement("2d", st)), {"xor", "circle", "spiral", "sine"})

    def test_tab_prompt_names(self):  # real names listed in input order; hidden = x0..x7
        from wsp import datatab
        from wsp.run_a1 import build_prompt
        st = init_mlp([8, 16, 16, 1], np.random.default_rng(0))
        meta = dict(layers=[8, 16, 16, 1], label="high_earner", features=datatab.FEATURES)
        p = build_prompt("tab", st, meta, True, np.random.default_rng(0), 3, input_names=datatab.FEATURES)
        self.assertIn("input 1 = income", p)
        self.assertIn("VALID_ANSWERS", p)
        p = build_prompt("tab", st, meta, True, np.random.default_rng(0), 3, input_names=None)
        self.assertIn("input 1 = x1", p)
        self.assertNotIn("input 1 = income", p)

    def test_first_trial_and_provenance(self):  # fresh sample indices; model id and CLI version stored with the reply
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "claude")
            out = dict(result="no json here", session_id="s", modelUsage={"claude-test-1": {}}, total_cost_usd=0.0)
            with open(fake, "w") as fh:
                fh.write(f"#!/bin/sh\n[ \"$1\" = --version ] && {{ echo 9.9.9; exit 0; }}\ncat >/dev/null\necho '{json.dumps(out)}'\n")
            os.chmod(fake, 0o755)
            llm = LLM("claude-cli", "sonnet", rpm=0, cache_dir=os.path.join(d, "cache"), claude_bin=fake)
            _, recs = run_trial(llm, "xor2d", 1, 0.7, 12)
            self.assertEqual(recs[0]["trial"], 12)
            self.assertEqual(recs[0]["provenance"]["model_ids"], ["claude-test-1"])
            self.assertEqual(recs[0]["provenance"]["cli_version"], "9.9.9")
            llm2 = LLM("claude-cli", "sonnet", rpm=0, cache_dir=os.path.join(d, "cache"), claude_bin=fake)
            _, recs2 = run_trial(llm2, "xor2d", 1, 0.7, 12)  # from the cache: provenance comes back too
            self.assertEqual(llm2.calls, 0)
            self.assertEqual(recs2[0]["provenance"]["model_ids"], ["claude-test-1"])

    def test_stage_b_prompts_and_text_fault(self):  # scratch prompts unchanged; repair prompts carry the damaged state
        from wsp import repair
        from wsp.run_b import conditions
        for t in lenet.LENET_TASKS:
            self.assertEqual(lenet.base_prompt(t), lenet.base_prompt(t, None))
            self.assertNotIn("CURRENT", lenet.base_prompt(t))
        st = lenet.init_state(np.random.default_rng(0))
        p = lenet.base_prompt("lenet_mnist", start=(st, "accuracy 0.5"))
        self.assertIn("repairing", p)
        self.assertIn("accuracy 0.5", p)
        back, err = lenet.parse(p[p.index("CURRENT WEIGHTS"):])  # the shown weights parse back to the damaged state
        self.assertIsNone(err)
        np.testing.assert_allclose(back["fc.weight"], np.round(st["fc.weight"], 2))
        damaged, info = repair.damage("text_agnews", "swap", 0)
        self.assertEqual(damaged["Business"]["words"], {"Technology": 1.0})
        self.assertEqual(info["classes"], ["Business", "Technology"])
        self.assertIn("CURRENT OUTPUT LAYER", text.base_prompt("text_agnews", start=(damaged, "d")))
        self.assertEqual(text.parse("text_agnews", text.base_prompt("text_agnews", start=(damaged, "d")))[0], damaged)
        conds = conditions(["lenet_mnist", "text_sst2"], ["fcswap", "swap"])
        self.assertEqual([c for _, c, _ in conds],
                         ["lenet_mnist", "repair_fcswap_lenet_mnist", "text_sst2", "repair_swap_text_sst2"])
        self.assertTrue(all(c in repair.REPAIR_TASKS for _, c, f in conds if f))

    @unittest.skipUnless(lenet.reference_files("lenet_mnist"), "needs nets_lenet_e10")
    def test_stage_b_lenet_faults(self):  # weight-only faults, no image data needed
        from wsp import repair
        clean = repair.clean_state("lenet_mnist", 0)
        sw, _ = repair.damage("lenet_mnist", "fcswap", 0)
        np.testing.assert_array_equal(sw["fc.weight"][[3, 5]], clean["fc.weight"][[5, 3]])
        np.testing.assert_array_equal(sw["conv1.weight"], clean["conv1.weight"])
        sc, _ = repair.damage("lenet_mnist", "scale", 0)
        np.testing.assert_allclose(sc["fc.bias"], np.round(clean["fc.bias"] * 0.1, 2))
        n1, n2 = repair.damage("lenet_mnist", "noise", 0)[0], repair.damage("lenet_mnist", "noise", 0)[0]
        np.testing.assert_array_equal(n1["conv2.weight"], n2["conv2.weight"])  # seeded
        self.assertFalse(np.allclose(n1["conv2.weight"], clean["conv2.weight"]))

    def test_stage_c_kernel_protocol(self):  # MCP round trip, metering, submit; tiny random model on CPU, no downloads
        try:
            import subprocess
            import torch
            from safetensors.torch import load_file
            from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
            tok = AutoTokenizer.from_pretrained(text.MODEL, local_files_only=True)  # any cached tokenizer will do
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"needs torch, transformers, safetensors and a cached tokenizer: {e}")
        from wsp import lm_tasks
        from wsp.run_c import AUDIT, KERNEL
        with tempfile.TemporaryDirectory() as d:
            cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
            torch.manual_seed(0)
            Qwen2ForCausalLM(cfg).save_pretrained(os.path.join(d, "start"))
            tok.save_pretrained(os.path.join(d, "start"))
            with open(os.path.join(d, "task.json"), "w") as fh:
                json.dump(dict(forward_budget=3, max_tool_calls=4, call_timeout=60, dev={"x": 1}), fh)
            call = lambda i, name, **kw: dict(jsonrpc="2.0", id=i, method="tools/call", params=dict(name=name, arguments=kw))
            msgs = [dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion="2025-06-18")),
                    dict(jsonrpc="2.0", method="notifications/initialized"), dict(jsonrpc="2.0", id=2, method="tools/list"),
                    call(3, "python", code="with torch.no_grad(): model.model.embed_tokens.weight[0, 0] = 5.0\nprint(dev['x'])"),
                    call(4, "python", code="model(torch.tensor([[1, 2], [3, 4]]))\nprint(budget()['forward_used'])"),
                    call(5, "python", code="model(torch.tensor([[1], [2]]))"),  # 2 + 2 > 3: over budget
                    call(6, "submit"), call(7, "python", code="print(torch.is_grad_enabled())"),
                    call(8, "python", code="print(1)")]  # 5th python call: over the limit of 4
            r = subprocess.run([sys.executable, KERNEL, d], input="".join(json.dumps(m) + "\n" for m in msgs),
                               capture_output=True, text=True, timeout=300)
            out = {m["id"]: m for m in map(json.loads, r.stdout.splitlines())}
            self.assertEqual(sorted(out), [1, 2, 3, 4, 5, 6, 7, 8], r.stderr[-2000:])
            text_of = lambda i: out[i]["result"]["content"][0]["text"]
            self.assertEqual([t["name"] for t in out[2]["result"]["tools"]], ["python", "submit"])
            self.assertTrue(text_of(3).startswith("1"))
            self.assertTrue(text_of(4).startswith("2"))
            self.assertIn("BudgetExceeded", text_of(5))
            self.assertTrue(text_of(7).startswith("False"))
            self.assertIn("REFUSED", text_of(8))
            sub = load_file(os.path.join(d, "submission.safetensors"))
            self.assertEqual(list(sub), ["model.embed_tokens.weight"])
            self.assertEqual(float(sub["model.embed_tokens.weight"][0, 0]), 5.0)
            ledger = [json.loads(l) for l in open(os.path.join(d, "ledger.jsonl"))]
            self.assertEqual(sum(l.get("units", 0) for l in ledger), 2)
        self.assertTrue(lm_tasks.correct("The capital is Paris.", ["Paris"]))
        self.assertFalse(lm_tasks.correct("It is 1234", ["23"]))  # numbers match whole, not inside longer numbers
        self.assertTrue(lm_tasks.correct("Bogotá", ["Bogota"]))
        import re as _re
        self.assertTrue(_re.search(AUDIT["gradients"], "loss.backward()"))


if __name__ == "__main__":
    unittest.main()
