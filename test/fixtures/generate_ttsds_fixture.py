"""Write ``ttsds_fixture.json`` and ``ttsds_inputs.npz`` with the code of TTSDS.

The expected values come from upstream's own functions, never from this package. The
modules of upstream that need no model are loaded from their files, so torch and the
feature extractors are not necessary.

Run in a separate environment, with a clone of https://github.com/ttsds/ttsds at
commit 8ce85ad9e1072a542dc2a6735932a991ebf6e442::

    uv venv -p 3.12 venv
    uv pip install --python venv/bin/python numpy==1.26.4 scipy==1.14.1 pandas==2.2.3
    venv/bin/python test/fixtures/generate_ttsds_fixture.py path/to/ttsds
"""
import ast
import importlib.util
import json
import subprocess
import sys
import types
import typing
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

COMMIT = "8ce85ad9e1072a542dc2a6735932a991ebf6e442"
HERE = Path(__file__).parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method(path, class_name, name, namespace):
    """One method of a class, compiled from upstream's source text."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.returns = None
    for arg in node.args.args:
        arg.annotation = None
    exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
    return namespace[name]


def main(clone):
    head = subprocess.check_output(["git", "-C", clone, "rev-parse", "HEAD"], text=True)
    assert head.strip() == COMMIT, head
    source = Path(clone) / "src" / "ttsds"

    for name in ("ttsds", "ttsds.util", "ttsds.util.dataset", "ttsds.util.cache"):
        sys.modules[name] = types.ModuleType(name)
    dataset_module = sys.modules["ttsds.util.dataset"]
    dataset_module.Dataset = dataset_module.DataDistribution = object
    for name in ("cache", "load_cache", "check_cache", "hash_md5"):
        setattr(sys.modules["ttsds.util.cache"], name, None)
    distances = load("ttsds.util.distances", source / "util" / "distances.py")
    load("ttsds.util.parallel_distances", source / "util" / "parallel_distances.py")
    benchmark = load("upstream_benchmark", source / "benchmarks" / "benchmark.py")

    inputs, expected = {}, {}

    def store(key, value):
        inputs[key] = value
        return value

    # Distances.
    rng = np.random.default_rng(1)

    def normal(rows, dims=None, mean=0.0, std=1.0):
        shape = rows if dims is None else (rows, dims)
        return rng.normal(mean, std, shape)

    constant_a, constant_b = normal(30, 4), normal(25, 4)
    constant_a[:, 1] = constant_b[:, 1] = 3.0
    with_nan_1d = normal(20)
    with_nan_1d[3] = np.nan
    cases = {
        "1d_same_size": (normal(40), normal(40, mean=1)),
        "1d_first_larger": (normal(73), normal(31, mean=0.5, std=2)),
        "1d_second_larger": (normal(31), normal(73, mean=0.5, std=2)),
        "1d_equal": (normal(20),) * 2,
        "1d_far": (normal(20), normal(20, mean=1e4)),
        "1d_one_sample": (normal(1), normal(50)),
        "1d_constant": (np.full(10, 2.0), np.full(12, 5.0)),
        "1d_float32": (normal(64).astype(np.float32), normal(50, mean=1).astype(np.float32)),
        "1d_nan": (with_nan_1d, normal(20)),
        "nd_full_rank": (normal(50, 5), normal(40, 5, mean=1, std=2)),
        "nd_float32": (normal(60, 8).astype(np.float32), normal(70, 8, 0.3).astype(np.float32)),
        "nd_equal": (normal(30, 6),) * 2,
        "nd_far": (normal(30, 4), normal(30, 4, mean=1e3, std=10)),
        "nd_rank_deficient": (normal(12, 32), normal(15, 32, mean=0.5, std=1.5)),
        "nd_constant_column": (constant_a, constant_b),
        "nd_constant": (np.ones((5, 3)), np.zeros((5, 3))),
        "nd_one_row_both": (normal(1, 3), normal(1, 3, mean=2)),
    }
    expected["distances"] = {}
    for name, (x, y) in cases.items():
        x, y = store(f"distance/{name}/x", x), store(f"distance/{name}/y", y)
        function = distances.wasserstein_distance if x.ndim == 1 else distances.frechet_distance
        expected["distances"][name] = float(function(x, y))
        if name == "nd_full_rank":
            statistics = (np.mean(y, axis=0), np.cov(y, rowvar=False))
            expected["distance_to_statistics"] = float(function(x, statistics))

    bad_nd = normal(9, 3)
    bad_nd[0, 0] = np.nan
    errors = {"nd_nan": (bad_nd, normal(9, 3)), "nd_one_row": (normal(1, 3), normal(9, 3))}
    for name, (x, y) in errors.items():
        x, y = store(f"error/{name}/x", x), store(f"error/{name}/y", y)
        try:
            distances.frechet_distance(x, y)
        except (ValueError, AssertionError):
            continue
        raise AssertionError(f"upstream does not fail for {name}")

    # The features of the default suite, read from upstream's source.
    suite = ast.parse((source / "ttsds.py").read_text())
    assigned = {
        n.targets[0].id: n.value
        for n in suite.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }
    classes = {}
    for path in (source / "benchmarks").glob("*/*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                call = {
                    k.arg: ast.unparse(k.value)
                    for n in ast.walk(node)
                    if isinstance(n, ast.Call)
                    for k in n.keywords
                    if k.arg in ("category", "dimension")
                }
                classes[node.name] = call
    features = {}
    for key, value in zip(assigned["BENCHMARKS"].keys, assigned["BENCHMARKS"].values):
        factor = classes[value.id]["category"].split(".")[1].lower()
        if factor != "environment":
            dimension = classes[value.id]["dimension"].split(".")[1]
            features[key.value] = (factor, dimension)
    expected["features"] = {key: factor for key, (factor, _) in features.items()}

    init = next(
        n
        for c in suite.body
        if isinstance(c, ast.ClassDef) and c.name == "BenchmarkSuite"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    arguments = init.args.args[-len(init.args.defaults) :]
    weights = next(d for a, d in zip(arguments, init.args.defaults) if a.arg == "category_weights")
    weights = eval(ast.unparse(weights), {"BenchmarkCategory": benchmark.BenchmarkCategory})
    expected["weights"] = {c.name.lower(): w for c, w in weights.items() if w}

    # Scores of a whole set, with compute_score and aggregate_df of upstream.
    class Stored(benchmark.Benchmark):
        def get_distribution(self, dataset):
            return dataset.data[self.key]

        def _get_distribution(self, dataset):
            raise NotImplementedError

    rng = np.random.default_rng(2)
    sizes = {"test": 24, "ref_a": 30, "ref_b": 18, "zeros": 20, "ones": 22, "normal": 26}
    shifts = {"test": 0.4, "ref_a": 0.0, "ref_b": 0.2, "zeros": 4.0, "ones": 5.0, "normal": 2.5}
    sets = {}
    for set_name, rows in sizes.items():
        data = {}
        for key, (_, dimension) in features.items():
            if dimension == "ONE_DIMENSIONAL":
                value = normal(rows, mean=shifts[set_name])
            else:
                value = normal(rows, 6, mean=shifts[set_name]).astype(np.float32)
            data[key] = store(f"set/{set_name}/{key}", value)
        sets[set_name] = types.SimpleNamespace(name=set_name, data=data)
    references = [sets["ref_a"], sets["ref_b"]]
    noise = [sets["zeros"], sets["ones"], sets["normal"]]

    rows, per_feature = [], {}
    for key, (factor, dimension) in features.items():
        stored = Stored(
            key,
            benchmark.BenchmarkCategory[factor.upper()],
            benchmark.BenchmarkDimension[dimension],
            "",
        )
        score, (noise_name, reference_name) = stored.compute_score(
            sets["test"], references, noise
        )
        per_feature[key] = {
            "score": float(score),
            "noise": noise_name,
            "reference": reference_name,
        }
        rows.append(
            {
                "benchmark_name": key,
                "benchmark_category": factor.upper(),
                "dataset": "test",
                "score": score,
                "time_taken": 0.0,
                "noise_dataset": noise_name,
                "reference_dataset": reference_name,
            }
        )
    aggregate = method(source / "ttsds.py", "BenchmarkSuite", "aggregate_df", {"pd": pd})
    table = aggregate(types.SimpleNamespace(category_weights=weights), pd.DataFrame(rows))
    means = dict(zip(table["benchmark_category"], table["score_mean"].astype(float)))
    expected["set"] = {
        "features": per_feature,
        "total": means.pop("OVERALL"),
        "factors": {k.lower(): v for k, v in means.items()},
    }

    # The clips of the first reference set: the two sample() calls of the suite.
    sample = method(source / "util" / "dataset.py", "Dataset", "sample", {"np": np})

    class Clips:
        def __init__(self, count):
            self.count, self.indices = count, None

        def __len__(self):
            return self.count if self.indices is None else len(self.indices)

    expected["first_reference"] = {}
    for count in (7, 100, 250):
        clips = Clips(count)
        for _ in ("hubert_token", "hubert_token_sr"):
            sample(clips, min(100, len(clips)))
        expected["first_reference"][str(count)] = clips.indices.tolist()

    expected["versions"] = {
        "ttsds_commit": COMMIT,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }
    np.savez_compressed(HERE / "ttsds_inputs.npz", **inputs)
    (HERE / "ttsds_fixture.json").write_text(json.dumps(expected, indent=1) + "\n")
    print(f"{len(cases)} distance cases in, {len(expected['distances'])} out")
    print(f"{len(features)} features scored over {len(sets)} sets")


if __name__ == "__main__":
    main(sys.argv[1])
