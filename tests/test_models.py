"""Tests for ethau.models (layers, tensor conversion, model, inference)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch  # noqa: E402

from ethau.config import ModelConfig  # noqa: E402
from ethau.data.graphs import AccountGraph  # noqa: E402
from ethau.models.data import FeatureScaler, make_loader, symlog, to_data  # noqa: E402
from ethau.models.inference import predict_logits  # noqa: E402
from ethau.models.layers import BayesianLinear  # noqa: E402
from ethau.models.static import EthauStatic  # noqa: E402

CLASS_INDEX = {"a": 0, "b": 1, "c": 2}


def _graphs(n: int = 12, seed: int = 0) -> list[AccountGraph]:
    rng = np.random.default_rng(seed)
    graphs = []
    for index in range(n):
        n_first, n_second = int(rng.integers(2, 6)), int(rng.integers(1, 5))
        x = np.vstack([rng.lognormal(2, 2, size=(1 + n_first, 5)), np.zeros((n_second, 5))])
        edges = [(0, i) if i % 2 else (i, 0) for i in range(1, 1 + n_first)]
        edges += [(1, 1 + n_first + j) for j in range(n_second)]
        graphs.append(
            AccountGraph(
                f"0x{index:040x}",
                "abc"[index % 3],
                x,
                np.array(edges).T,
                rng.lognormal(0, 2, size=(len(edges), 2)),
                np.array([0] + [1] * n_first + [2] * n_second),
            )
        )
    return graphs


GRAPHS = _graphs()
SCALER = FeatureScaler.fit(GRAPHS)


def _batch(graphs: list[AccountGraph] | None = None) -> Batch:
    return Batch.from_data_list([to_data(g, SCALER, CLASS_INDEX) for g in graphs or GRAPHS])


def _model(**overrides: object) -> EthauStatic:
    torch.manual_seed(0)
    settings = {"hidden_dim": 16, "heads": 2, "p_hidden": 0.3, "p_edge": 0.3, "p_attention": 0.3}
    return EthauStatic(5, 3, 3, ModelConfig(**{**settings, **overrides}))  # type: ignore[arg-type]


# ----------------------------------------------------------- BayesianLinear --


def test_bayesian_linear_mean_pass_is_deterministic() -> None:
    torch.manual_seed(0)
    layer = BayesianLinear(8, 3)
    inputs = torch.randn(5, 8)
    first, second = layer(inputs, sample=False), layer(inputs, sample=False)
    assert torch.equal(first, second) and float(layer.kl.detach()) == 0.0
    expected = inputs @ layer.weight_mu.T + layer.bias_mu
    assert torch.allclose(first, expected, atol=1e-6)


def test_bayesian_linear_samples_in_evaluation_mode() -> None:
    # The defect of the original code: weights were sampled only when module.training was set.
    torch.manual_seed(0)
    layer = BayesianLinear(8, 3, rho_init=-1.0).eval()
    inputs = torch.randn(5, 8)
    first, second = layer(inputs, sample=True), layer(inputs, sample=True)
    assert not torch.allclose(first, second)
    assert float(layer.kl.detach()) != 0.0


def test_kl_estimate_matches_the_closed_form_for_a_gaussian_prior() -> None:
    torch.manual_seed(0)
    layer = BayesianLinear(6, 4, prior_pi=1.0, prior_sigma1=0.7, rho_init=-1.5)
    inputs = torch.randn(2, 6)
    estimates = []
    for _ in range(4000):
        layer(inputs, sample=True)
        estimates.append(float(layer.kl.detach()))
    mu = torch.cat([layer.weight_mu.flatten(), layer.bias_mu]).detach()
    sigma = torch.nn.functional.softplus(
        torch.cat([layer.weight_rho.flatten(), layer.bias_rho])
    ).detach()
    closed_form = float((torch.log(0.7 / sigma) + (sigma**2 + mu**2) / (2 * 0.7**2) - 0.5).sum())
    standard_error = float(np.std(estimates) / math.sqrt(len(estimates)))
    assert abs(np.mean(estimates) - closed_form) < 4 * standard_error + 1e-3


def test_scale_mixture_log_prior_matches_scipy() -> None:
    layer = BayesianLinear(3, 2, prior_pi=0.3, prior_sigma1=1.5, prior_sigma2=0.2)
    values = torch.tensor([-2.0, -0.1, 0.0, 0.4, 3.0], dtype=torch.float64)
    reference = np.log(
        0.3 * norm.pdf(values.numpy(), 0, 1.5) + 0.7 * norm.pdf(values.numpy(), 0, 0.2)
    ).sum()
    assert math.isclose(float(layer._log_prior(values)), reference, rel_tol=1e-9)


def test_bayesian_linear_gradients_and_validation() -> None:
    torch.manual_seed(0)
    layer = BayesianLinear(4, 2)
    output = layer(torch.randn(3, 4), sample=True)
    (output.sum() + layer.kl).backward()
    for parameter in layer.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    rho_gradient = layer.weight_rho.grad
    assert rho_gradient is not None and rho_gradient.abs().sum() > 0
    assert "kl" not in layer.state_dict()  # the KL buffer is not part of a checkpoint
    assert "in_features=4" in repr(layer)
    with pytest.raises(ValueError, match="prior"):
        BayesianLinear(4, 2, prior_pi=0.0)


# ---------------------------------------------------------- tensor conversion --


def test_symlog_and_scaler_statistics() -> None:
    assert np.allclose(symlog(np.array([-9.0, 0.0, 9.0])), [-np.log(10), 0.0, np.log(10)])
    featured = np.concatenate([g.x[g.hop < 2] for g in GRAPHS])
    assert np.allclose(SCALER.node_mean, np.log1p(featured).mean(axis=0))
    assert np.allclose(SCALER.node_std, np.log1p(featured).std(axis=0))
    scaled = np.concatenate([SCALER.transform_nodes(g.x)[g.hop < 2] for g in GRAPHS])
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-9) and np.allclose(
        scaled.std(axis=0), 1, atol=1e-9
    )
    edges = np.concatenate([SCALER.transform_edges(g.edge_attr) for g in GRAPHS])
    assert np.allclose(edges.mean(axis=0), 0, atol=1e-9) and np.allclose(
        edges.std(axis=0), 1, atol=1e-9
    )
    # Nodes without features stay exactly zero.
    assert all(np.all(SCALER.transform_nodes(g.x)[g.hop == 2] == 0) for g in GRAPHS)
    restored = FeatureScaler.from_dict(SCALER.to_dict())
    assert all(np.array_equal(getattr(restored, k), getattr(SCALER, k)) for k in SCALER.to_dict())


def test_scaler_edge_cases() -> None:
    constant = AccountGraph(
        "0x1",
        "a",
        np.array([[3.0, 1.0], [3.0, 2.0]]),
        np.zeros((2, 0), dtype=int),
        np.zeros((0, 1)),
        np.array([0, 1]),
    )
    scaler = FeatureScaler.fit([constant])
    assert scaler.node_std[0] == 1.0 and np.allclose(scaler.transform_nodes(constant.x)[:, 0], 0.0)
    assert scaler.edge_mean.tolist() == [0.0] and scaler.edge_std.tolist() == [1.0]
    with pytest.raises(ValueError, match="at least one graph"):
        FeatureScaler.fit([])
    empty = AccountGraph(
        "0x2", "a", np.zeros((1, 2)), np.zeros((2, 0), dtype=int), np.zeros((0, 1)), np.array([0])
    )
    with pytest.raises(ValueError, match="no node with features"):
        FeatureScaler.fit([empty])


def test_to_data_adds_reverse_edges_with_a_flag() -> None:
    graph = GRAPHS[0]
    data = to_data(graph, SCALER, CLASS_INDEX)
    e = graph.n_edges
    assert data.x.shape == (graph.n_nodes, 5) and data.x.dtype == torch.float32
    assert data.edge_index.shape == (2, 2 * e) and data.edge_attr.shape == (2 * e, 3)
    assert torch.equal(data.edge_index[:, :e], torch.from_numpy(graph.edge_index))
    assert torch.equal(data.edge_index[:, e:], torch.from_numpy(graph.edge_index).flip(0))
    assert torch.equal(data.edge_attr[:e, :2], data.edge_attr[e:, :2])
    assert data.edge_attr[:e, 2].sum() == 0 and data.edge_attr[e:, 2].sum() == e
    assert data.y.tolist() == [0] and data.hop.tolist() == graph.hop.tolist()
    assert to_data(graph, SCALER, {"b": 0, "c": 1}).y.tolist() == [-1]  # class unknown to the model


def test_loader_order_and_seeded_shuffle() -> None:
    plain = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=5)
    assert torch.cat([b.y for b in plain]).tolist() == [i % 3 for i in range(12)]

    def order(seed: int) -> list[float]:
        loader = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=5, shuffle=True, seed=seed)
        return torch.cat([b.x[b.ptr[:-1], 0] for b in loader]).tolist()

    assert order(1) == order(1) and order(1) != order(2)


# --------------------------------------------------------------------- model --


def test_forward_shapes_and_parameter_count() -> None:
    model = _model()
    batch = _batch()
    assert model(batch).shape == (12, 3) and model.embed(batch).shape == (12, 16)
    assert model.n_parameters() == sum(p.numel() for p in model.parameters())
    assert float(model.kl().detach()) != 0.0  # training mode: the Bayesian head was sampled
    assert float(_model(head="linear").kl().detach()) == 0.0
    with pytest.raises(ValueError, match="n_classes"):
        EthauStatic(5, 3, 1, ModelConfig())


def test_evaluation_is_deterministic_without_sources() -> None:
    model = _model().eval()
    batch = _batch()
    assert model.mc_sources == frozenset()
    assert torch.equal(model(batch), model(batch)) and float(model.kl().detach()) == 0.0


@pytest.mark.parametrize("source", ["hidden", "edge", "attention", "weights"])
def test_each_source_alone_makes_evaluation_stochastic(source: str) -> None:
    model = _model().eval()
    batch = _batch()
    model.set_mc_sources([source])
    torch.manual_seed(1)
    outputs = torch.stack([model(batch) for _ in range(6)])
    assert outputs.std(dim=0).max() > 1e-4, source
    assert not model.training  # the model itself stays in evaluation mode
    model.set_mc_sources([])
    assert torch.equal(model(batch), model(batch))


def test_sources_that_cannot_act_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown sources"):
        _model().set_mc_sources(["noise"])
    with pytest.raises(ValueError, match=r"\['weights'\] are inactive"):
        _model(head="linear").set_mc_sources(["weights"])
    with pytest.raises(ValueError, match=r"\['attention', 'edge'\] are inactive"):
        _model(n_layers=0).set_mc_sources(["attention", "edge"])
    with pytest.raises(ValueError, match=r"\['hidden'\] are inactive"):
        _model(p_hidden=0.0).set_mc_sources(["hidden"])


def test_mode_switches_keep_attention_dropout_consistent() -> None:
    model = _model()
    assert all(conv.training for conv in model.convs)
    model.eval()
    assert not any(conv.training for conv in model.convs)
    model.set_mc_sources(["attention"])
    assert all(conv.training for conv in model.convs) and not model.training
    model.train()
    model.eval()
    assert all(conv.training for conv in model.convs)  # the chosen source survives mode switches
    model.set_mc_sources(["hidden"])
    assert not any(conv.training for conv in model.convs)


def test_prediction_does_not_depend_on_the_other_accounts_in_the_batch() -> None:
    model = _model().eval()
    together = model(_batch())
    alone = torch.cat([model(_batch([graph])) for graph in GRAPHS])
    assert torch.allclose(together, alone, atol=1e-5)
    reordered = model(_batch(GRAPHS[::-1])).flip(0)
    assert torch.allclose(together, reordered, atol=1e-5)


def test_graph_layers_use_the_neighbourhood_and_the_mlp_variant_does_not() -> None:
    graph = GRAPHS[0]
    changed_x = graph.x.copy()
    changed_x[1:] *= 3.0  # change every neighbour, keep the target
    changed = AccountGraph(
        graph.account_id, graph.label, changed_x, graph.edge_index, graph.edge_attr, graph.hop
    )
    gnn = _model().eval()
    assert not torch.allclose(gnn(_batch([graph])), gnn(_batch([changed])), atol=1e-4)
    mlp = _model(n_layers=0, readout="target").eval()
    assert torch.allclose(mlp(_batch([graph])), mlp(_batch([changed])), atol=1e-6)
    no_edge_features = _model(use_edge_features=False).eval()
    heavier = AccountGraph(
        graph.account_id, graph.label, graph.x, graph.edge_index, graph.edge_attr * 50, graph.hop
    )
    assert torch.allclose(
        no_edge_features(_batch([graph])), no_edge_features(_batch([heavier])), atol=1e-6
    )
    assert not torch.allclose(gnn(_batch([graph])), gnn(_batch([heavier])), atol=1e-4)


# ----------------------------------------------------------------- inference --


def test_predict_logits_deterministic_and_stochastic() -> None:
    model = _model()
    loader = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=5)
    single = predict_logits(model, loader, n_passes=30)
    assert single.shape == (1, 12, 3) and single.dtype == np.float32
    assert np.array_equal(single, predict_logits(model, loader))
    sampled = predict_logits(model, loader, n_passes=8, sources=("hidden", "weights"), seed=3)
    assert sampled.shape == (8, 12, 3) and sampled.std(axis=0).max() > 1e-4
    assert np.array_equal(
        sampled, predict_logits(model, loader, n_passes=8, sources=("hidden", "weights"), seed=3)
    )
    assert not np.array_equal(
        sampled, predict_logits(model, loader, n_passes=8, sources=("hidden", "weights"), seed=4)
    )
    # The first passes do not depend on how many passes are requested.
    assert np.array_equal(
        sampled[:3],
        predict_logits(model, loader, n_passes=3, sources=("hidden", "weights"), seed=3),
    )
    with pytest.raises(ValueError, match="n_passes"):
        predict_logits(model, loader, n_passes=0)


def test_predict_logits_restores_the_state_of_the_model_and_of_the_generator() -> None:
    model = _model()
    loader = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=5)
    model.train()
    model.set_mc_sources(["edge"])
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    predict_logits(model, loader, n_passes=4, sources=("hidden",), seed=9)
    assert torch.equal(torch.rand(3), expected_next)  # global random state untouched
    assert model.training and model.mc_sources == frozenset({"edge"})
    with pytest.raises(ValueError, match="inactive"):
        predict_logits(_model(head="linear"), loader, sources=("weights",))


def test_bayesian_head_gives_epistemic_uncertainty_at_inference() -> None:
    from ethau.uncertainty.decomposition import decompose, probs_from_logits

    model = _model()
    assert isinstance(model.head, BayesianLinear)
    with torch.no_grad():
        model.head.weight_rho.fill_(-1.0)  # a posterior with visible spread
    loader = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=12)
    stochastic = decompose(
        probs_from_logits(predict_logits(model, loader, n_passes=30, sources=("weights",)))
    )
    deterministic = decompose(probs_from_logits(predict_logits(model, loader, n_passes=30)))
    assert stochastic.epistemic.min() > 0 and np.all(deterministic.epistemic == 0)


def test_predict_logits_restores_cuda_generator_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CUDA branch is exercised with recording stand-ins (no GPU in the test environment)."""
    restored: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["cuda-state"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    loader = make_loader(GRAPHS, SCALER, CLASS_INDEX, batch_size=6)
    predict_logits(_model(), loader, n_passes=2, sources=("hidden",))
    assert restored == [["cuda-state"]]
