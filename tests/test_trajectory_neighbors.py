import importlib
import sys
import types

import pandas as pd


def _import_make_neighbor_dict():
    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ModuleNotFoundError:
            sys.modules["torch"] = types.ModuleType("torch")
    if "pykalman" not in sys.modules:
        try:
            importlib.import_module("pykalman")
        except ModuleNotFoundError:
            pykalman_stub = types.ModuleType("pykalman")
            pykalman_stub.KalmanFilter = object
            sys.modules["pykalman"] = pykalman_stub

    from utils.trajectory import make_neighbor_dict

    return make_neighbor_dict


def _make_window(agent_id, meta_id, frames, xs, ys):
    return [
        {
            "frame": frame,
            "agent_id": agent_id,
            "x": float(x),
            "y": float(y),
            "scene": "scene0",
            "agent_type": 0,
            "meta_id": meta_id,
        }
        for frame, x, y in zip(frames, xs, ys)
    ]


def test_make_neighbor_dict_matches_observation_endpoint():
    make_neighbor_dict = _import_make_neighbor_dict()

    traj_df = pd.DataFrame(
        _make_window(
            agent_id=0,
            meta_id=0,
            frames=range(20),
            xs=[0.0] * 20,
            ys=[0.0] * 20,
        )
    )
    hist_df = pd.DataFrame(
        _make_window(
            agent_id=1,
            meta_id=10,
            frames=range(0, 10),
            xs=[1.0] * 10,
            ys=[0.0] * 10,
        )
        + _make_window(
            agent_id=1,
            meta_id=11,
            frames=range(9, 19),
            xs=[1.0] * 10,
            ys=[0.0] * 10,
        )
    )

    neighbor_dict = make_neighbor_dict(
        traj_df, hist_df, nth=9, num_threshold=4, range_threshold=4.0
    )

    assert neighbor_dict[0] == [10]


def test_make_neighbor_dict_evaluates_distance_at_observation_endpoint():
    make_neighbor_dict = _import_make_neighbor_dict()

    traj_df = pd.DataFrame(
        _make_window(
            agent_id=0,
            meta_id=0,
            frames=range(20),
            xs=[0.0] * 20,
            ys=[0.0] * 20,
        )
    )
    # Neighbor 1 approaches from far away (x=10) to near (x=1) at frame=9.
    hist_df = pd.DataFrame(
        _make_window(
            agent_id=1,
            meta_id=20,
            frames=range(0, 10),
            xs=list(range(10, 0, -1)),
            ys=[0.0] * 10,
        )
        + _make_window(
            agent_id=1,
            meta_id=21,
            frames=range(9, 19),
            xs=list(range(1, 11)),
            ys=[0.0] * 10,
        )
    )

    neighbor_dict = make_neighbor_dict(
        traj_df, hist_df, nth=9, num_threshold=4, range_threshold=4.0
    )

    assert neighbor_dict[0] == [20]


def test_make_neighbor_dict_filters_self_range_and_limit():
    make_neighbor_dict = _import_make_neighbor_dict()

    traj_df = pd.DataFrame(
        _make_window(
            agent_id=0,
            meta_id=0,
            frames=range(20),
            xs=[0.0] * 20,
            ys=[0.0] * 20,
        )
    )
    hist_rows = (
        _make_window(0, 1, range(0, 10), [0.0] * 10, [0.0] * 10)
        + _make_window(1, 2, range(0, 10), [2.0] * 10, [0.0] * 10)
        + _make_window(2, 3, range(0, 10), [1.0] * 10, [0.0] * 10)
        + _make_window(3, 4, range(0, 10), [3.0] * 10, [0.0] * 10)
        + _make_window(4, 5, range(0, 10), [5.0] * 10, [0.0] * 10)
    )
    hist_df = pd.DataFrame(hist_rows)

    neighbor_dict = make_neighbor_dict(
        traj_df, hist_df, nth=9, num_threshold=2, range_threshold=4.0
    )

    assert neighbor_dict[0] == [3, 2]
