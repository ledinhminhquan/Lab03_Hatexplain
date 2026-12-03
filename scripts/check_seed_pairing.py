"""Whether a seed gives the two arms of each seed-paired comparison the same start: the same initial state and the
same first epoch of training batches.

The seed-paired intervals of the sensitivity analysis (``scripts/report_tables.py``, ``seed_paired_interval``; Table A2
of the report) match the runs of two arms by seed. That takes out what a seed does to both arms only when the seed gives
both the same initial weights and the same order of training batches. For each comparison of
``report_tables.SENSITIVITY`` (the main and the secondary comparison of Option 2, the lambda-0 ablation and the four
simple effects of the 2x2 design), each family of Option 2 (``FAMILIES``) and each number of classes whose metrics the
comparison reads, this check rebuilds the model of every run of both arms with the code of the commit that trained it,
on the CPU: ``git archive`` of the commit's ``src`` into a temporary folder, then a child process that imports that code
(``--probe``) runs ``train.prepare(cfg)``, ``train.seed_everything(seed)`` and ``build_model``, as ``train.run`` does
before it moves the model to its device. Both training commits build the model on the CPU after seeding, and their
training loader draws its order from a generator of its own seeded with the seed, so the CPU build gives the state and
the order that the run started from on any device. A verdict is ``same`` when the runs of each seed, on both sides, give
one SHA-256 of the initial state (every tensor of the state dict, by name) and one of the post ids of the first epoch's
batches, in order: the hashes are compared, and no post id is printed or written. The seeds of an arm must give as many
different states and orders as there are seeds (``distinct_starts``), else the hashes would not see the seed.

The runs of an arm are its archived runs in the results folder (``report_tables._archived_runs``, grouped as ``hx
table`` groups them), each with the configuration of its ``result.json`` and the commit that its environment records
(R1's runs record none: ``R1_COMMIT``); the secondary comparison takes each arm at its lambda*, from the record of the
choice in the archive. A family whose runs are not archived (BERT, before the GPU runs are integrated) gets the planned
runs (``analysis_tables.planned_config``, seeds ``SEEDS``) at ``GPU_COMMIT``, the commit of the GPU bundle, with every
lambda of the grid in its secondary comparison, whose lambda* is chosen once the grid has run. BERT is built offline
from the checkpoint in the data folder's Hugging Face cache, at the revision that its commit pins. The child reads
copies of the caches and of the GloVe subset (``DATA_FILES``) in the temporary folder: nothing in the data folder is
written.

Writes ``results/seed_pairing.md`` (``OUTPUT``): how it was made (the commits, the BERT checkpoint, the libraries), one
row per comparison, family and number of classes with its two sides (arm, lambda, the blocks or the plan their runs
come from, with the commit), the seeds paired and the two verdicts (``same``, or ``differs`` with the seeds and the
number of tensors), then how many different starts the seeds of each family give. Exit code 1 when a verdict is not
``same`` or the seeds do not give different starts (the file records it), or on an error (one line
``check_seed_pairing.py: error: ...``, nothing written). Without git, or outside a checkout whose history holds the
training commits, it says why it skips and writes nothing (exit code 0).

Usage: ``python scripts/check_seed_pairing.py [--results results] [--out results/seed_pairing.md]`` (from a checkout
with its history; about ten minutes on a laptop CPU). The child, which the check runs:
``python scripts/check_seed_pairing.py --probe REQUEST ANSWER``, with ``PYTHONPATH`` the commit's ``src``.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

# The standard library only at module level: the child (--probe) imports the hxrepro of the commit it rebuilds.

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
OUTPUT = REPO / "results" / "seed_pairing.md"
#: The commit of R1's runs, whose result.json records none (README: R0 and R1 ran at it, before env.code existed).
R1_COMMIT = "bbc2a0ca3bd69d6167cbabeba3e5acb81082146d"
#: The commit of the GPU bundle (README: the bundle of phase 2 was built at it), which trains R2 and the BERT presets.
GPU_COMMIT = "878d4cc1a5eccb4961cf528e4e00cf81b13f6857"
#: The families of Option 2 (``analysis_tables.FAMILIES``), with their names in the output.
FAMILIES = {"birnn_hatexplain": "BiRNN-HateXplain", "bert_hatexplain": "BERT-HateXplain"}
#: The variants that the GPU trains: an arm of theirs without archived runs is rebuilt from the plan.
GPU_VARIANTS = ("bert_hatexplain",)
#: The seeds of a planned arm (``scripts/run_matrix.py``'s ``DEFAULT_SEEDS``).
SEEDS = (42, 43, 44)
#: The data files that the child reads, by token mode, relative to the data folder: each is copied into its own.
DATA_FILES = {"word": ("cache/aligned_word.jsonl.gz", "cache/aligned_word.report.json", "glove/glove840b_subset.npz"),
              "bert": ("cache/aligned_bert.jsonl.gz", "cache/aligned_bert.report.json")}
#: How the output names each comparison, by its section (a simple effect of the 2x2 design: its key follows).
SECTION_WORDS = {"main": "main comparison", "conditional": "secondary comparison", "ablation": "lambda-0 ablation",
                 "2x2": "2x2 simple effect"}


# --- the child: the start of each run, with the code that sys.path gives ----------------------------------------------

def seed_states(configs: Sequence[Mapping], vectors: Mapping | None = None) -> list[dict]:
    """What ``train.run`` starts from, for each configuration of ``configs`` (a ``TrainConfig`` as ``result.json``
    stores it), with the ``hxrepro`` that ``sys.path`` gives (in the child, the commit's): ``train.prepare(cfg)``
    (``vectors`` in place of the cached GloVe subset, when given), ``train.seed_everything(cfg.seed)`` and
    ``build_model``, on the CPU. For each: its run id and seed, the SHA-256 of its initial state (every tensor of the
    state dict with its name, in order) and of each tensor, the SHA-256 of the post ids of the first epoch's training
    batches (each id on a line, an empty line closing each batch), and the numbers of those batches and posts."""
    from hxrepro import train
    from hxrepro.config import TrainConfig
    from hxrepro.models.factory import build_model

    states = []
    for number, config in enumerate(configs, 1):
        cfg = TrainConfig(**config)
        data = train.prepare(cfg) if vectors is None else train.prepare(cfg, vectors)
        train.seed_everything(cfg.seed)  # as train.run does, right before it builds the model
        model = build_model(cfg, None if data.vocab is None else data.vocab.embeddings)
        whole, tensors = hashlib.sha256(), {}
        for name, tensor in model.state_dict().items():
            raw = tensor.detach().cpu().contiguous().numpy().tobytes()
            tensors[name] = hashlib.sha256(raw).hexdigest()
            whole.update(name.encode("utf8") + b"\n" + raw)
        del model
        order, batches, posts = hashlib.sha256(), 0, 0
        for batch in data.loaders["train"]:  # a loader of its own: the first epoch, as training draws it
            for post_id in batch["post_ids"]:
                order.update(post_id.encode("utf8") + b"\n")
            order.update(b"\n")
            batches, posts = batches + 1, posts + len(batch["post_ids"])
        states.append({"run_id": cfg.run_id, "seed": cfg.seed, "state": whole.hexdigest(), "tensors": tensors,
                       "order": order.hexdigest(), "batches": batches, "posts": posts})
        print(f"check_seed_pairing: {number}/{len(configs)} {cfg.run_id}", flush=True)
    return states


def probe(request: Path, answer: Path) -> None:
    """The child: the starts (``seed_states``) of the configurations of ``request`` (``{"root": <the commit's code>,
    "configs": [...]}``), with the libraries that built them and the BERT checkpoint and revision that the code pins,
    into ``answer``. ``ValueError`` unless ``hxrepro`` comes from the commit's code (``PYTHONPATH``)."""
    asked = json.loads(Path(request).read_text(encoding="utf8"))
    import hxrepro

    root, where = Path(asked["root"]).resolve(), Path(hxrepro.__file__).resolve()
    if root not in where.parents:
        raise ValueError(f"hxrepro was imported from {where}, not from the commit's code in {root}")
    states = seed_states(asked["configs"])
    from hxrepro.models import factory

    libraries = {name: sys.modules[name].__version__ for name in ("torch", "transformers") if name in sys.modules}
    Path(answer).write_text(json.dumps({"hxrepro": str(where), "libraries": libraries,
                                        "bert_name": getattr(factory, "BERT_NAME", None),
                                        "bert_revision": getattr(factory, "BERT_REVISION", None), "states": states},
                                       indent=1) + "\n", encoding="utf8")


# --- the runs of each comparison --------------------------------------------------------------------------------------

class Arm(NamedTuple):
    """A run of one side of a comparison: its run id and seed, its configuration as ``result.json`` stores it, the
    commit that trained it (or will), and where it comes from (its block of the archive, or ``planned``)."""

    run_id: str
    seed: int
    config: dict
    commit: str
    source: str


class Side(NamedTuple):
    """One side of a comparison: its arm, its lambdas (the grid's, while lambda* is not chosen yet) and its runs."""

    arm: str
    lambdas: tuple[float, ...]
    runs: tuple[Arm, ...]


class Pairing(NamedTuple):
    """A comparison b - a of the sensitivity analysis, for one family and number of classes."""

    family: str
    comparison: str
    classes: int
    a: Side
    b: Side


def _sibling(name: str):
    """The script ``name`` beside this one, imported under its own name as the scripts import each other when they run
    from their folder (once: an imported one is reused)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # as an import registers it: its dataclasses look their module up there
        spec.loader.exec_module(module)
    return sys.modules[name]


def _commit(run) -> str:
    """The commit that trained an archived run (``analysis_tables.Run``): the one its environment records, or for R1's
    runs, which record none, ``R1_COMMIT``. ``ValueError`` for another run that records none, or one trained from a
    changed tree, whose code no commit holds."""
    code = (run.result.get("env") or {}).get("code") or {}
    where = f"{run.path.parent.name}/{run.path.name}"
    if code.get("git_commit"):
        if code.get("dirty"):
            raise ValueError(f"{where} was trained from a changed tree: no commit holds its code")
        return code["git_commit"]
    if run.path.parent.name == "r1":
        return R1_COMMIT
    raise ValueError(f"{where} records no commit of its code")


def _lambda_star(results_dir: Path, variant: str) -> dict[str, float] | None:
    """lambda* of each arm of ``variant`` that the archive's record of the choice gives; None without the record."""
    from hxrepro import selection

    records = sorted(Path(results_dir).glob(f"*/{selection.SELECTION_FILES[variant]}"))
    if not records:
        return None
    record = json.loads(records[0].read_text(encoding="utf8"))
    return {arm: float(record["arms"][arm]["selected_lambda"]) for arm in selection.LAMBDA_ARMS}


def _side(runs: Mapping, variant: str, arm: str, lambdas: Sequence[float], classes: int) -> Side:
    """The runs of ``arm`` of ``variant`` with ``classes`` at each of ``lambdas``: the archived ones (``runs``, by
    group), else, for a variant of ``GPU_VARIANTS``, the planned ones at ``GPU_COMMIT``; ``ValueError`` for an arm of
    another variant without archived runs."""
    from hxrepro import analysis_tables

    found = []
    for value in lambdas:
        group = analysis_tables.Group(variant, arm, float(value), classes)
        if runs.get(group):
            found += [Arm(run.cfg.run_id, run.cfg.seed, run.result["config"], _commit(run), run.path.parent.name)
                      for run in runs[group]]
        elif variant in GPU_VARIANTS:
            for seed in SEEDS:
                cfg = analysis_tables.planned_config(group, seed)
                found.append(Arm(cfg.run_id, seed, dataclasses.asdict(cfg), GPU_COMMIT, "planned"))
        else:
            raise ValueError(f"no archived run of {group.label} with {classes} classes")
    return Side(arm, tuple(float(value) for value in lambdas), tuple(found))


def pairings(results_dir: Path) -> list[Pairing]:
    """Each comparison of ``report_tables.SENSITIVITY`` for each family of ``FAMILIES`` and each number of classes of
    its metrics, with the runs of its two sides; none for a secondary comparison whose arms both keep lambda 100."""
    from hxrepro import selection

    report_tables = _sibling("report_tables")
    classes_of = dict(report_tables.MAIN_METRICS)
    runs = report_tables._archived_runs(Path(results_dir))
    found = []
    for variant in FAMILIES:
        star = _lambda_star(results_dir, variant)
        for comparison in report_tables.SENSITIVITY:
            if comparison.section == "conditional" and star and set(star.values()) == {selection.MAIN_LAMBDA}:
                continue  # both arms keep lambda 100: no secondary comparison
            words = SECTION_WORDS[comparison.section] + (f" {comparison.contrast}" if comparison.section == "2x2"
                                                         else "")
            for classes in sorted({classes_of.get(metric, 3) for metric in comparison.metrics}, reverse=True):
                sides = []
                for arm in (comparison.side_a, comparison.side_b):
                    if comparison.section == "conditional":
                        lambdas = (star[arm],) if star else selection.GRID  # lambda* not chosen yet: the grid
                    else:
                        lambdas = (0.0,) if arm == report_tables.UNSUPERVISED else (selection.MAIN_LAMBDA,)
                    sides.append(_side(runs, variant, arm, lambdas, classes))
                found.append(Pairing(variant, f"{words}: {comparison.side_b} - {comparison.side_a}", classes,
                                     *sides))
    return found


# --- rebuilding the runs with the code of their commits ---------------------------------------------------------------

def skip_reason(repo: Path) -> str | None:
    """Why the arms cannot be rebuilt here, whatever the archive holds: no git, or ``repo`` no checkout of its own;
    None when git runs in a checkout (``lacking_commits`` then tests the commits of the archive's runs)."""
    if shutil.which("git") is None:
        return "git is not installed"
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != Path(repo).resolve():
        return f"{repo} is no git checkout"
    return None


def lacking_commits(repo: Path, commits: Iterable[str]) -> str | None:
    """Why the arms cannot be rebuilt in ``repo``, a checkout (``skip_reason`` is None): the commits of ``commits``
    that its history lacks (a shallow clone, a copy without the history); None when it holds them all."""
    missing = [commit[:7] for commit in sorted(set(commits))
               if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{commit}^{{commit}}"],
                                 capture_output=True).returncode != 0]
    return f"the history of {repo} lacks commit {', '.join(missing)}" if missing else None


def archive_code(repo: Path, commit: str, folder: Path) -> Path:
    """The ``src`` folder of ``commit`` (``git archive`` of ``repo``), extracted into ``folder``, which it returns."""
    made = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", commit, "src"], capture_output=True)
    if made.returncode != 0:
        raise ValueError(f"git archive of {commit[:7]} failed: {made.stderr.decode('utf8', 'replace').strip()}")
    Path(folder).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(made.stdout)) as archive:
        if hasattr(tarfile, "data_filter"):  # the extraction filters (PEP 706): Python 3.10.12, 3.11.4, 3.12 and later
            archive.extractall(folder, filter="data")
        else:  # an earlier Python, whose extractall takes no filter: the tar is git archive of this repository
            archive.extractall(folder)
    return Path(folder)


def copy_data(data_dir: Path, modes: Iterable[str], folder: Path) -> Path:
    """Copies of the ``DATA_FILES`` of the token ``modes`` from ``data_dir`` in ``folder``, which it returns;
    ``ValueError`` naming the files that ``data_dir`` lacks."""
    names = [name for mode in sorted(set(modes)) for name in DATA_FILES[mode]]
    missing = [name for name in names if not (Path(data_dir) / name).is_file()]
    if missing:
        raise ValueError(f"{data_dir} lacks {', '.join(missing)}: `hx data` writes the caches, `hx data --glove` the "
                         "GloVe subset")
    for name in names:
        (Path(folder) / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(data_dir) / name, Path(folder) / name)
    return Path(folder)


def rebuild(code: Path, configs: Sequence[Mapping], data: Path, hf_home: Path, work: Path) -> dict:
    """The child's answer (``probe``) for ``configs``, rebuilt with the ``hxrepro`` of ``code/src``, the data folder
    ``data`` and the Hugging Face cache ``hf_home``, offline. ``ValueError`` when the child fails."""
    request, answer = Path(work) / "request.json", Path(work) / "answer.json"
    request.write_text(json.dumps({"root": str(code), "configs": list(configs)}), encoding="utf8")
    env = {**os.environ, "PYTHONPATH": str(Path(code) / "src"), "HX_DATA_DIR": str(data), "HF_HOME": str(hf_home),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DISABLE_SAFETENSORS_CONVERSION": "1"}
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe", str(request), str(answer)],
                          env=env)
    if done.returncode != 0 or not answer.is_file():
        raise ValueError(f"the child that rebuilds the runs with the code in {code} failed (exit code "
                         f"{done.returncode}; its output is above)")
    return json.loads(answer.read_text(encoding="utf8"))


def rebuild_all(found: Sequence[Pairing], repo: Path, data_dir: Path, hf_home: Path) -> tuple[dict, dict]:
    """The start of every run of ``found`` by (commit, run id), each commit's runs rebuilt by one child with that
    commit's code (``archive_code`` of ``repo``) and copies of ``data_dir``'s files; and what each child reports (its
    libraries, the BERT revision that its code pins), by commit."""
    by_commit: dict[str, dict[str, dict]] = {}
    for pairing in found:
        for arm in (*pairing.a.runs, *pairing.b.runs):
            by_commit.setdefault(arm.commit, {})[arm.run_id] = arm.config
    states, children = {}, {}
    with tempfile.TemporaryDirectory(prefix="check_seed_pairing_", ignore_cleanup_errors=True) as temp:
        modes = {"bert" if config.get("model") == "bert" else "word"
                 for configs in by_commit.values() for config in configs.values()}
        data = copy_data(data_dir, modes, Path(temp) / "data")
        for commit, configs in sorted(by_commit.items()):
            work = Path(temp) / commit[:12]
            code = archive_code(repo, commit, work / "code")
            answer = rebuild(code, list(configs.values()), data, hf_home, work)
            children[commit] = {key: value for key, value in answer.items() if key != "states"}
            states.update({(commit, state["run_id"]): state for state in answer["states"]})
    return states, children


# --- the verdicts -----------------------------------------------------------------------------------------------------

class Verdict(NamedTuple):
    """The seeds that a pairing pairs, and its two verdicts: on the initial state and on the first epoch."""

    pairing: Pairing
    seeds: tuple[int, ...]
    state: str
    order: str

    @property
    def same(self) -> bool:
        return self.state == self.order == "same"


def _seeds(seeds: Iterable[int]) -> str:
    seeds = sorted(seeds)
    return f"seed{'' if len(seeds) == 1 else 's'} {', '.join(map(str, seeds))}"


def judge(pairing: Pairing, states: Mapping) -> Verdict:
    """Whether the runs of each seed of ``pairing``, on both sides, start alike (module docstring), from ``states`` by
    (commit, run id): ``same``, or ``differs`` naming the seeds (and for the state the tensors that differ). A seed that
    one side holds and the other does not is a verdict of its own: unpaired."""
    seeds_a, seeds_b = ({arm.seed for arm in side.runs} for side in (pairing.a, pairing.b))
    seeds = tuple(sorted(seeds_a & seeds_b))
    if seeds_a != seeds_b:
        unpaired = f"unpaired: {_seeds(seeds_a ^ seeds_b)} on one side only"
        return Verdict(pairing, seeds, unpaired, unpaired)
    tensors, orders = {}, []
    for seed in seeds:
        found = [states[arm.commit, arm.run_id] for arm in (*pairing.a.runs, *pairing.b.runs) if arm.seed == seed]
        if len({state["state"] for state in found}) > 1:
            names = sorted(set().union(*(state["tensors"] for state in found)))
            tensors[seed] = (sum(len({state["tensors"].get(name) for state in found}) > 1 for name in names),
                             len(names))
        if len({state["order"] for state in found}) > 1:
            orders.append(seed)
    state = "same" if not tensors else "differs: " + "; ".join(
        f"seed {seed}, {differ} of {total} tensors" for seed, (differ, total) in sorted(tensors.items()))
    return Verdict(pairing, seeds, state, "same" if not orders else f"differs: {_seeds(orders)}")


def distinct_starts(found: Sequence[Pairing], states: Mapping) -> list[tuple[str, int, int, int, int]]:
    """Per family and number of classes, from the first side of its first comparison at its first lambda: its seeds,
    and how many different initial states and first epochs they give (as many as the seeds, when the hashes see the
    seed): ``(family, classes, seeds, states, orders)``."""
    rows, seen = [], set()
    for pairing in found:
        if (pairing.family, pairing.classes) in seen:
            continue
        seen.add((pairing.family, pairing.classes))
        side = pairing.a
        runs = [states[arm.commit, arm.run_id] for arm in side.runs
                if float(arm.config["att_lambda"]) == side.lambdas[0]]
        rows.append((pairing.family, pairing.classes, len({state["seed"] for state in runs}),
                     len({state["state"] for state in runs}), len({state["order"] for state in runs})))
    return rows


def _lambdas(side: Side) -> str:
    values = ", ".join(f"{value:g}" for value in side.lambdas)
    return f"λ = {values}" if len(side.lambdas) == 1 else f"λ in {{{values}}} (λ* not chosen yet)"


def _sources(side: Side) -> str:
    return ", ".join(f"{source} ({commit[:7]})" for source, commit in sorted({(arm.source, arm.commit)
                                                                              for arm in side.runs}))


def markdown(verdicts: Sequence[Verdict], starts: Sequence[tuple], children: Mapping) -> str:
    """The text of ``OUTPUT``: how it was made, one row per verdict, and the different starts of the seeds."""
    libraries = sorted({(name, version) for child in children.values()
                        for name, version in (child.get("libraries") or {}).items()})
    bert = {arm.commit for verdict in verdicts for arm in (*verdict.pairing.a.runs, *verdict.pairing.b.runs)
            if arm.config.get("model") == "bert"}
    checkpoints = sorted({(children[commit].get("bert_name"), children[commit]["bert_revision"]) for commit in bert
                          if children.get(commit, {}).get("bert_revision")})
    made = (f"Written by `python scripts/check_seed_pairing.py`; do not edit. For each comparison of the sensitivity "
            f"analysis (Table A2; `scripts/report_tables.py`), each family and number of classes, the model of every "
            f"run of both sides is rebuilt on the CPU with the code of the commit that trained it (`git archive` of "
            f"{', '.join(sorted(commit[:7] for commit in children))}): `train.prepare`, `train.seed_everything(seed)` "
            f"and `build_model`, as `train.run` does before it moves the model to its device. \"same\": the runs of "
            f"each seed, on both sides, give one SHA-256 of the initial state (every tensor of the state dict) and one "
            f"of the post ids of the first epoch's batches, in order (no id is written). The runs: archived ones with "
            f"their `result.json` configuration and commit; planned ones (`analysis_tables.planned_config`, seeds "
            f"{', '.join(map(str, SEEDS))}) at {GPU_COMMIT[:7]}, the commit of the GPU bundle, for a family that "
            f"results/ does not hold yet.")
    if checkpoints:
        made += (" BERT: " + "; ".join(f"{name or 'the checkpoint'} at revision {revision[:7]}"
                                       for name, revision in checkpoints) + ", from the cache, offline.")
    if libraries:
        made += f" Libraries of this check: {', '.join(f'{name} {version}' for name, version in libraries)}."
    lines = ["# Seed pairing of the compared arms", "", made, "",
             "| Model | Comparison (b - a) | Classes | Side a | Side b | Seeds | Initial state | First epoch |",
             "|---|---|---|---|---|---|---|---|"]
    for verdict in verdicts:
        pairing = verdict.pairing
        sides = (f"`{side.arm}`, {_lambdas(side)}: {_sources(side)}" for side in (pairing.a, pairing.b))
        cells = [FAMILIES[pairing.family], pairing.comparison, str(pairing.classes), *sides,
                 ", ".join(map(str, verdict.seeds)), verdict.state, verdict.order]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Different seeds, different starts (the first side of the first comparison): " + "; ".join(
        f"{FAMILIES[family]}, {classes} classes: {seeds} seeds, {states} initial states, {orders} first epochs"
        for family, classes, seeds, states, orders in starts) + "."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that a seed gives the arms of each seed-paired comparison the "
                                                 "same initial state and first epoch (writes results/seed_pairing.md).")
    parser.add_argument("--results", type=Path, default=REPO / "results", help="the archive (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="the file written (default: %(default)s)")
    parser.add_argument("--probe", nargs=2, type=Path, metavar=("REQUEST", "ANSWER"),
                        help="the child: rebuild the runs of REQUEST with the hxrepro of PYTHONPATH into ANSWER")
    args = parser.parse_args(argv)
    if args.probe:  # before anything imports hxrepro: the child's is the commit's
        probe(*args.probe)
        return 0
    from hxrepro import paths
    from hxrepro.cli import tolerant_console

    tolerant_console()
    try:
        reason = skip_reason(REPO)  # before the archive is read: no git means a skip whatever results/ holds
        if reason is None:
            found = pairings(args.results)
            reason = lacking_commits(REPO, {arm.commit for pairing in found
                                            for arm in (*pairing.a.runs, *pairing.b.runs)})
        if reason is not None:
            print(f"check_seed_pairing.py: skipped, nothing written: {reason} (each run is rebuilt with the code of "
                  "the commit that trained it)")
            return 0
        data_dir = paths.data_dir()
        states, children = rebuild_all(found, REPO, data_dir,
                                       Path(os.environ.get("HF_HOME") or data_dir / "hf_cache"))
    except (ValueError, FileNotFoundError) as err:
        print(f"check_seed_pairing.py: error: {err}", file=sys.stderr)
        return 1
    verdicts = [judge(pairing, states) for pairing in found]
    starts = distinct_starts(found, states)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    paths.write_atomic(args.out, markdown(verdicts, starts, children).encode("utf8"))
    for verdict in verdicts:
        pairing = verdict.pairing
        print(f"{FAMILIES[pairing.family]}, {pairing.comparison}, {pairing.classes} classes: initial state "
              f"{verdict.state}; first epoch {verdict.order}")
    alike = sum(verdict.same for verdict in verdicts)
    apart = all(seeds == states_ == orders for _, _, seeds, states_, orders in starts)
    print(f"wrote {args.out}: {alike} of {len(verdicts)} comparisons start alike; the seeds "
          f"{'give' if apart else 'do not give'} different starts")
    return 0 if alike == len(verdicts) and apart else 1


if __name__ == "__main__":
    sys.exit(main())
