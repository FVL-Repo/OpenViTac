"""Regression checks for relative actions and tactile prefix handling."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def test_relative_action_round_trip():
    # Load only the two numerical transforms so this check does not need JAX.
    import ast
    import dataclasses
    source = (config.RUNTIME / "src/openpi/transforms.py").read_text()
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name in {"DeltaActions", "AbsoluteActions"}]
    namespace = {"dataclasses": dataclasses, "np": np, "DataTransformFn": object}
    code = compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])), "transforms.py", "exec",
                   flags=__import__("__future__").annotations.compiler_flag)
    exec(code, namespace)
    state = np.arange(8, dtype=np.float32)
    targets = np.stack([state + 1, state + 3])
    data = {"state": state, "actions": targets.copy()}
    mask = (True,) * 7 + (False,)
    data = namespace["DeltaActions"](mask)(data)
    np.testing.assert_array_equal(data["actions"][:, :7], [[1] * 7, [3] * 7])
    np.testing.assert_array_equal(data["actions"][:, 7], targets[:, 7])
    data = namespace["AbsoluteActions"](mask)(data)
    np.testing.assert_array_equal(data["actions"], targets)


def test_prefix_order_uses_shared_tactile_encoder():
    import ast
    import math
    torch = pytest.importorskip("torch")
    source = (config.RUNTIME / "src/openpi/models_pytorch/pi0_pytorch.py").read_text()
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PI0Pytorch")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "embed_prefix")
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "pi0_pytorch.py", "exec"), namespace)
    model = types.SimpleNamespace(
        tactile_image_keys={"left", "right"}, tactile_encoder_type="anytouch2",
        anytouch2_encoder=lambda image: torch.full((1, 36, 4), image),
        paligemma_with_expert=types.SimpleNamespace(
            embed_image=lambda image: torch.full((1, 2, 4), image),
            embed_language_tokens=lambda _: torch.full((1, 1, 4), 5.0)),
        _apply_checkpoint=lambda fn, *args: fn(*args))
    keys = ("left", "right", "head", "wrist")
    embeddings, padding, attention = namespace["embed_prefix"](
        model, list(zip(keys, (1.0, 2.0, 3.0, 4.0))), {key: torch.tensor([True]) for key in keys},
        torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
    assert embeddings.shape == (1, 77, 4)
    assert embeddings[0, :, 0].tolist() == [1.0] * 36 + [2.0] * 36 + [3.0] * 2 + [4.0] * 2 + [10.0]
    assert padding.all() and not attention.any()


def test_lerobot_history_stays_in_episode():
    torch = pytest.importorskip("torch")
    module = pytest.importorskip("lerobot.common.datasets.lerobot_dataset")
    dataset = types.SimpleNamespace(
        episode_data_index={"from": torch.tensor([0, 3]), "to": torch.tensor([3, 6])},
        delta_indices={"left_tactile_image": [-6, -4, -2, 0]},
    )
    indices, padding = module.LeRobotDataset._get_query_indices(dataset, 3, 1)
    assert indices["left_tactile_image"] == [3, 3, 3, 3]
    assert padding["left_tactile_image_is_pad"].tolist() == [True, True, True, False]
