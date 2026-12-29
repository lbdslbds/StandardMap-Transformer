import math
import unittest
from copy import deepcopy

import torch

from standard_map.evaluation import rollout
from standard_map.models import (
    CONTROLS,
    MODEL_NAMES,
    TransformerModel,
    build_backbone,
    build_model,
    encode,
    match_width,
)
from standard_map.sequence import CfCCell, LTCCell, MinGRUCell, RBFKANLayer, SelectiveBlock


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameter_matching_finds_closest_width_without_trial_allocations(self):
        config = dict(window=8, hidden=64, layers=1, heads=4, dropout=0.05)
        for name in MODEL_NAMES:
            width = match_width(name, 19228, config)
            if name in CONTROLS or name == "linear":
                self.assertEqual(width, 64)
                continue
            step = 4 if name == "transformer" else 1
            self.assertEqual(width % step, 0)
            deltas = []
            for candidate in [width - step, width, width + step]:
                model = build_model(name, **{**config, "hidden": candidate})
                deltas.append(abs(sum(p.numel() for p in model.parameters()) - 19228))
            self.assertEqual(deltas[1], min(deltas))
            self.assertLess(deltas[1], 0.02 * 19228)

    @torch.inference_mode()
    def test_univariate_lstm_batch_invariance_for_timed_transfer(self):
        torch.manual_seed(2301)
        cpu = build_backbone("lstm", 8, 39, 2, 2, 0.05, features=1).eval()
        test = torch.randn(1024, 96, 1)
        reference = cpu(test[:, :8])
        path = rollout(cpu, test[:128, :8], 50)
        for device in ["cpu", *(["xpu"] if torch.xpu.is_available() else [])]:
            model = deepcopy(cpu).to(device)
            series = test.to(device)
            for count in (1, 128, 152, 360, 512, 1024):
                with self.subTest(device=device, count=count):
                    scores = model(series[:count, :8]).cpu()
                    torch.testing.assert_close(scores, reference[:count], atol=1e-5, rtol=1e-5)
            actual = rollout(model, series[:128, :8], 50).cpu()
            torch.testing.assert_close(actual, path, atol=1e-5, rtol=1e-5)

    def test_every_model_supports_predictions_and_learning(self):
        devices = ["cpu"]
        if torch.xpu.is_available():
            devices.append("xpu")
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            x = torch.rand(3, 4, 2, device=device) * math.tau
            for name in MODEL_NAMES:
                with self.subTest(name=name, device=device):
                    model = build_model(name, 4, 8, 2, 2, 0.1).to(device)
                    y = model(x)
                    self.assertEqual(y.shape, (3, 2))
                    self.assertTrue(((y >= 0) & (y <= math.tau)).all())
                    if name in CONTROLS:
                        self.assertEqual(sum(p.numel() for p in model.parameters()), 0)
                        continue
                    loss = (model.backbone(encode(x)) - encode(x[:, -1])).square().mean()
                    loss.backward()
                    grads = [p.grad for p in model.parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                    self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_masked_observations_cannot_see_hidden_coordinates(self):
        torch.manual_seed(32)
        history = torch.rand(5, 4, 2)
        for mode in ("angle", "last-angle"):
            changed = history.clone()
            changed[:, :, 0] += 1.5
            if mode == "last-angle":
                changed[:, :-1, 1] += 0.42
            for name in MODEL_NAMES:
                with self.subTest(model=name, observation=mode):
                    model = build_model(name, 4, 8, 1, 2, 0, mode).eval()
                    torch.testing.assert_close(model(history), model(changed))

    def test_ltc_matches_implicit_update_and_has_a_positive_decay(self):
        cell = LTCCell(1, 2, substeps=2)
        with torch.no_grad():
            cell.conductance.weight.zero_()
            cell.conductance.bias.fill_(math.atanh(0.5))
        state = torch.ones(1, 2)
        x = torch.zeros(1, 1)
        torch.testing.assert_close(cell(x, state, elapsed=0), state)
        expected = state
        for _ in range(2):
            expected = (expected + 0.25) / (1 + 0.5 * (1.5 + math.log(2)))
        torch.testing.assert_close(cell(x, state), expected)
        self.assertTrue(torch.isfinite(cell(x, state, elapsed=1000)).all())

    def test_cfc_time_gate_and_mingru_recurrence(self):
        cell = CfCCell(1, 2)
        with torch.no_grad():
            cell.heads.weight.zero_()
            cell.heads.bias.copy_(torch.tensor([1, 1, 1, 1, -1, -1]))
        x, state = torch.ones(1, 1), torch.ones(1, 2)
        torch.testing.assert_close(cell(x, state, elapsed=0), torch.zeros_like(state))
        self.assertTrue((cell(x, state, elapsed=2) < cell(x, state, elapsed=1)).all())
        simple = MinGRUCell(1, 2)
        with torch.no_grad():
            simple.projection.weight.zero_()
            simple.projection.bias.zero_()
        torch.testing.assert_close(simple(x, state), state * 0.5)

    def test_causal_ssm_and_additive_kan(self):
        ssm = SelectiveBlock(8, 0).eval()
        x = torch.randn(2, 5, 8)
        y = x.clone()
        y[:, 3:] += torch.randn_like(y[:, 3:])
        torch.testing.assert_close(ssm(x)[:, :3], ssm(y)[:, :3])
        layer = RBFKANLayer(2, 3)
        f = layer(torch.tensor([[1.0, 1.0], [1, 0], [0, 1], [0, 0]]))
        torch.testing.assert_close(f[0] + f[3], f[1] + f[2])

    def test_transformer_has_positions_and_keeps_original_interface(self):
        torch.manual_seed(16)
        model = TransformerModel(2, 8, 2, 2, 16, 0).eval()
        x = torch.rand(3, 5, 2)
        self.assertEqual(model(x).shape, (3, 2))
        self.assertFalse(torch.allclose(model(x), model(x[:, [2, 1, 0, 3, 4]])))

    def test_single_state_can_disable_sequence_parameters(self):
        """One observation leaves no earlier token or nonzero recurrent state."""
        torch.manual_seed(17)
        x = encode(torch.rand(7, 8, 2) * math.tau)
        for name in ("gru", "lstm", "cfc", "ssm", "transformer"):
            with self.subTest(model=name):
                net = build_model(name, 8, 16, 1, 2, 0).backbone.eval()
                single, history = net(x[:, -1:]), net(x)
                if name in ("gru", "lstm"):
                    unused = net.rnn.weight_hh_l0
                elif name == "cfc":
                    unused = net.cells[0].shared[0].weight[:, 4:]
                elif name == "ssm":
                    unused = net[1].log_a
                else:
                    unused = net.transformer_encoder.layers[0].self_attn.in_proj_weight[:32]
                with torch.no_grad():
                    unused.add_(torch.randn_like(unused))
                torch.testing.assert_close(net(x[:, -1:]), single)
                self.assertFalse(torch.allclose(net(x), history))
