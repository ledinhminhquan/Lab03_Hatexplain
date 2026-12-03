"""Up to three masked examples of explained toxic HateXplain test posts, as LaTeX for the report (spec section 7).

``make_examples(dataset_json, runs, post_ids=None, k=3)`` writes ``report/generated/examples.tex`` (``EXAMPLES_FILE``)
and returns its text. ``runs`` are one or two finished 3-class runs of a word model (BiRNN) trained on HateXplain and
explained (``test_predictions.jsonl`` and ``explanations_top5.jsonl``, or the ``.gz`` copies of ``results/``): the
first is the model the examples show, the second, when given, the model whose top 5 they set against it (for Option 2:
``as_run``, then ``proposed`` of the same seed). Without ``post_ids``, at most ``k`` (at most ``MAX_EXAMPLES``) posts
are chosen among those that can be shown, deterministically:

1. a post the first run predicts correctly whose top 5 match the annotators' rationale best: the highest token F1 (as
   ERASER scores a hard rationale), then the smallest post id;
2. a post the first run predicts wrongly, its most confident error: the highest probability of the predicted class,
   then the smallest post id;
3. with a second run, a post where the two runs' top 5 differ most: the fewest shared positions, then the largest
   difference of their token F1, then the smallest post id; only when they share at most ``MAX_SHARED`` of the five
   positions (clearly different). Otherwise there is no third example, and the console says why.

A post can be shown when it is a toxic test post (its majority label is not normal) that every run explains, whose
words in ``dataset_json`` are the model's own tokens (the word cache, ``align.load_cache("word")``: the positions of a
top 5 are then the dataset's words; each run's explanation must score exactly these words, else ``ValueError``) with the
same rationale, of ``MIN_TOKENS`` to ``MAX_TOKENS`` words, with a rationale of at least one word and at most
``MAX_RATIONALE_SHARE`` of them (masked, more would leave too little to read), each rationale word of ``MIN_MASKED``
characters or more (its mask keeps the first one), and only printable ASCII words (which LaTeX's fonts show). No word of
its rationale may stand outside it as well (ignoring case), nor inside a word outside it: lowercased and stripped of all
but letters and digits (``_letters``), no word outside the rationale contains a rationale word of ``MIN_STEM``
characters or more (a rationale word ``x`` stays readable in ``xs`` or ``x!``). ``post_ids`` names the posts instead,
in their order, each once; each must be one that can be shown.

Masking (``mask_tokens``): every word of the union of the annotators' rationales keeps only its first character,
followed by ``MASK``; since every rationale word of a shown post has more characters than its mask keeps, and none
stands outside its rationale, alone or inside another word, the text shows no masked word in full anywhere. The LaTeX
block opens with a content warning, then gives for each post its true label (the annotators' majority), each run's name
(its arm in the report's code face, ``\\code``, upright), prediction (the classes as the report names them,
``CLASS_NAMES``: hate speech, offensive, normal) and that class's probability, the rationale underlined and each run's
top 5 in bold. It is a fragment for ``\\input``: no float, no preamble, and it needs the report's ``\\code``. Nothing
prints a post's text: the command line prints the post ids.

Usage: ``python scripts/make_examples.py --runs RUN [RUN] [--dataset data/hatexplain/dataset.json] [--post-ids ID ...]
[--k 3] [--out report/generated/examples.tex]``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hxrepro import analysis_tables, paths
from hxrepro.config import TrainConfig
from hxrepro.data import align, dataset
from hxrepro.data.batching import LABELS
from hxrepro.evaluate import eraser, explain, paired
from hxrepro.evaluate.attention_stats import run_file
from hxrepro.train import PREDICTIONS_FILE, RESULT_FILE

#: Spec section 7: the report shows at most three masked examples.
MAX_EXAMPLES = 3
EXAMPLES_FILE = paths.REPO_ROOT / "report" / "generated" / "examples.tex"
MASK = "*"
MIN_TOKENS = explain.TOPK + 1  # a shorter post would be its own top 5
MAX_TOKENS = 30  # a few lines of a report column
MAX_RATIONALE_SHARE = 0.5
#: A rationale word of fewer letters and digits is not looked for inside the other words (it would be in most).
MIN_STEM = 2
#: A rationale word has at least this many characters: its mask keeps its first one, so a shorter word would be shown.
MIN_MASKED = 2
#: The third example's two top 5s differ clearly: they share at most this many positions.
MAX_SHARED = 3
NAMES = {"birnn_attn": "BiRNN-Attn", "birnn_hatexplain": "BiRNN-HateXplain"}
#: The three classes (the data's labels, ``LABELS[3]``) as the report names them.
CLASS_NAMES = {"hatespeech": "hate speech", "offensive": "offensive", "normal": "normal"}
assert set(CLASS_NAMES) == set(LABELS[3])
#: LaTeX's special characters in text, written so that every font encoding shows them.
LATEX = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
         "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}", "<": r"\textless{}",
         ">": r"\textgreater{}", "|": r"\textbar{}"}


def mask_token(token: str) -> str:
    """``token`` masked: its first character, then ``MASK``."""
    return token[:1] + MASK


def mask_tokens(tokens: Sequence[str], rationale: set[int] | frozenset[int]) -> list[str]:
    """``tokens`` with every position of ``rationale`` masked (``mask_token``) and every other one as it is."""
    return [mask_token(token) if j in rationale else token for j, token in enumerate(tokens)]


def latex_escape(text: str) -> str:
    """``text`` as LaTeX text: its special characters escaped (``LATEX``)."""
    return "".join(LATEX.get(char, char) for char in text)


@dataclass(frozen=True)
class _Explained:
    """What a run gives one post: its predicted class, that class's probability, the positions of its top 5, and the
    number of positions its explanation scores (the tokens the model saw)."""

    predicted: str
    probability: float
    top: frozenset[int]
    length: int


@dataclass(frozen=True)
class _Model:
    """A run of the examples: its directory, configuration, LaTeX name, and what it gives each explained post."""

    path: Path
    cfg: TrainConfig
    name: str
    posts: dict[str, _Explained]
    labels: dict[str, str]  # the true class of each test post, as the run's predictions give it


@dataclass(frozen=True)
class _Post:
    """A post the examples can show: its words, the positions of the annotators' rationale, and its true class."""

    post_id: str
    words: tuple[str, ...]
    rationale: frozenset[int]
    label: str


def _model_name(cfg: TrainConfig) -> str:
    """The LaTeX name of a run: its model, arm and lambda (``analysis_tables.group_of``) and its seed. The arm is a
    name from the code, set as the report sets those (``\\code``: the code face, in its own letter case)."""
    group = analysis_tables.group_of(cfg)
    name = latex_escape(NAMES.get(cfg.variant, cfg.variant))
    if group is not None and group.arm:
        name += " " + ("without attention supervision" if group.arm == analysis_tables.UNSUPERVISED
                       else rf"\code{{{latex_escape(group.arm)}}}")
    if cfg.train_att:
        name += rf" ($\lambda = {cfg.att_lambda:g}$)"
    return f"{name}, seed {cfg.seed}"


def _model(run_dir: Path) -> _Model:
    """The run in ``run_dir``; ``ValueError`` unless it is an explained 3-class run of a word model on HateXplain."""
    run_dir = Path(run_dir)
    try:
        cfg = TrainConfig(**json.loads((run_dir / RESULT_FILE).read_text(encoding="utf8"))["config"])
    except TypeError as err:  # a setting that TrainConfig does not know, as analysis_tables.collect catches it
        raise ValueError(f"{run_dir}: the config of its {RESULT_FILE} is not one that this code reads ({err})") from err
    if cfg.model == "bert":
        raise ValueError(f"{run_dir} is a BERT run: its top 5 are WordPiece positions, which are not the dataset's "
                         "words; give the run of a word model (BiRNN)")
    if cfg.num_classes != 3 or cfg.dataset != "hatexplain":
        raise ValueError(f"{run_dir} is a {cfg.num_classes}-class run trained on {cfg.dataset}: the examples need an "
                         "explained 3-class run trained on HateXplain")
    files = {name: run_file(run_dir, name) for name in (PREDICTIONS_FILE, eraser.EXPLANATIONS_FILE)}
    missing = [name for name, path in files.items() if path is None]
    if missing:
        raise ValueError(f"{run_dir} has no {' or '.join(missing)} (nor its .gz): explain the run first (hx explain)")
    predictions = paired.per_post_predictions(files[PREDICTIONS_FILE])
    posts = {}
    for record in paired.read_jsonl(files[eraser.EXPLANATIONS_FILE]):
        post_id = record["annotation_id"]
        if post_id not in predictions:
            raise ValueError(f"{files[eraser.EXPLANATIONS_FILE]} explains post {post_id}, which "
                             f"{files[PREDICTIONS_FILE]} does not predict")
        probs = predictions[post_id]["probs"]
        predicted = int(np.argmax(probs))
        rationale = record["rationales"][0]
        top = frozenset(t for span in rationale["hard_rationale_predictions"]
                        for t in range(span["start_token"], span["end_token"]))
        posts[post_id] = _Explained(LABELS[3][predicted], float(probs[predicted]), top,
                                    len(rationale["soft_rationale_predictions"]))
    labels = {post_id: LABELS[3][p["label"]] for post_id, p in predictions.items()}
    return _Model(run_dir, cfg, _model_name(cfg), posts, labels)


def _letters(word: str) -> str:
    """``word`` lowercased, with only its letters and digits: what stays readable of it inside another word."""
    return "".join(char for char in word.lower() if char.isalnum())


def _shown(post_id: str, raw: dataset.Post, cached: align.AlignedPost | None) -> _Post | str:
    """The post as the examples would show it, or why it cannot be shown (module docstring)."""
    label = dataset.majority_label(raw.labels, 3)
    if label == "normal":
        return "it is not a toxic post"
    words = tuple(raw.tokens)
    if any(len(vector) != len(words) for vector in raw.rationales):
        return "a rationale vector of it is not as long as its words"
    rationale = frozenset(j for j in range(len(words)) if any(vector[j] for vector in raw.rationales))
    if cached is None or tuple(cached.tokens) != words:
        return "the model's tokens (the word cache) are not its words in the dataset"
    if frozenset(j for j, values in enumerate(zip(*cached.masks)) if any(values)) != rationale:
        return "its rationale in the word cache is not the dataset's"
    if not MIN_TOKENS <= len(words) <= MAX_TOKENS:
        return f"it has {len(words)} words, not {MIN_TOKENS} to {MAX_TOKENS}"
    if not rationale or len(rationale) > MAX_RATIONALE_SHARE * len(words):
        return f"its rationale covers {len(rationale)} of its {len(words)} words"
    if any(len(words[j]) < MIN_MASKED for j in rationale):
        return (f"a word of its rationale has fewer than {MIN_MASKED} characters, which its mask (the first character "
                "and an asterisk) would show whole")
    masked = {words[j].lower() for j in rationale}
    outside = [word for j, word in enumerate(words) if j not in rationale]
    if any(word.lower() in masked for word in outside):
        return "a word of its rationale occurs outside it too, where it would not be masked"
    stems = {stem for stem in (_letters(words[j]) for j in rationale) if len(stem) >= MIN_STEM}
    if any(stem in _letters(word) for word in outside for stem in stems):
        return "a word outside its rationale contains a word of it, which would stay readable there"
    if not all(word.isascii() and word.isprintable() for word in words):
        return "a word of it is not printable ASCII"
    return _Post(post_id, words, rationale, label)


def _token_f1(top: frozenset[int], rationale: frozenset[int]) -> float:
    """The token F1 of a top 5 against a rationale, as ERASER's instance F1 of a hard rationale."""
    hits = len(top & rationale)
    return 2 * hits / (len(top) + len(rationale)) if hits else 0.0


def _choose(posts: dict[str, _Post], models: Sequence[_Model], k: int) -> list[tuple[str, str]]:
    """The posts of at most ``k`` examples by the rules of the module docstring, each with why it was chosen; prints
    why the third rule chose none when its post would show top 5s that do not differ clearly."""
    first, chosen = models[0], []

    def left() -> list[_Post]:
        taken = {post_id for post_id, _ in chosen}
        return [post for post_id, post in sorted(posts.items()) if post_id not in taken]

    def f1(model: _Model, post: _Post) -> float:
        return _token_f1(model.posts[post.post_id].top, post.rationale)

    right = [post for post in left() if first.posts[post.post_id].predicted == post.label]
    if right:
        best = min(right, key=lambda post: (-f1(first, post), post.post_id))
        chosen.append((best.post_id, f"predicted correctly; its top 5 match the rationale best (token F1 "
                                     f"{f1(first, best):.2f})"))
    wrong = [post for post in left() if first.posts[post.post_id].predicted != post.label]
    if wrong:
        worst = min(wrong, key=lambda post: (-first.posts[post.post_id].probability, post.post_id))
        chosen.append((worst.post_id, "predicted wrongly; the most confident error"))
    if len(models) == 2 and left() and len(chosen) < k:
        other = models[1]

        def shared(post: _Post) -> int:
            return len(first.posts[post.post_id].top & other.posts[post.post_id].top)

        apart = min(left(), key=lambda post: (shared(post), -abs(f1(first, post) - f1(other, post)), post.post_id))
        if shared(apart) <= MAX_SHARED:
            tokens = "token" if shared(apart) == 1 else "tokens"
            chosen.append((apart.post_id, f"the two models' top 5 differ most ({shared(apart)} shared {tokens})"))
        else:
            print(f"make_examples: no third example (top 5s that differ most): on every post left, the two runs share "
                  f"at least {shared(apart)} of their top-5 positions (post {apart.post_id}), and clearly different "
                  f"ones share at most {MAX_SHARED}")
    return chosen[:k]


def _post_line(post: _Post, top: frozenset[int]) -> str:
    """The post in LaTeX: the rationale masked and underlined, the top 5 in bold."""
    cells = []
    for j, word in enumerate(post.words):
        text = latex_escape(mask_token(word) if j in post.rationale else word)
        if j in top:
            text = rf"\textbf{{{text}}}"
        if j in post.rationale:
            text = rf"\underline{{{text}}}"
        cells.append(text)
    return r"\noindent " + " ".join(cells) + r"\par"


def _latex(chosen: Sequence[tuple[str, str]], posts: dict[str, _Post], models: Sequence[_Model]) -> str:
    lines = [
        "% Generated by scripts/make_examples.py; do not edit. Spec section 7: at most three explained toxic",
        "% HateXplain test posts, every word that an annotator marked as rationale masked to its first character and",
        "% '*'.",
        "% Runs: " + "; ".join(model.cfg.run_id for model in models),
        # the mark in words, tied to them, so that no line of the box holds it alone
        r"\noindent\fbox{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}{\small\textbf{Content warning.} The "
        r"examples below contain offensive and hateful language. Every word that an annotator marked as part of the "
        r"rationale is masked: only its first character is kept, followed by an asterisk~(*).}}\par",
        r"\smallskip",
        r"\noindent{\small Underlined: the annotators' rationale (the union of their marks). Bold: the five tokens "
        r"that the model on the line above attends to most (its [Attn] top 5).}\par",
    ]
    for number, (post_id, why) in enumerate(chosen, 1):
        post = posts[post_id]
        # the reason follows a colon, not parentheses: it may hold parentheses of its own (token F1, shared tokens)
        lines += ["", f"% Example {number}: post {post_id}", r"\medskip",
                  rf"\noindent\textbf{{Example {number}}}: {latex_escape(why)}. True label: "
                  rf"{CLASS_NAMES[post.label]}.\par"]
        for model in models:
            explained = model.posts[post_id]
            hits = len(explained.top & post.rationale)
            # upright, as the report's text names the models; the probability in words (p is GMB's exponent there)
            lines += [rf"\noindent {model.name}: predicted {CLASS_NAMES[explained.predicted]} "
                      rf"(probability {explained.probability:.2f}); {hits} of its top 5 in the rationale.\par",
                      _post_line(post, explained.top)]
    return "\n".join(lines) + "\n"


def chosen_posts(tex: str) -> list[str]:
    """The post ids of the examples of a text that ``make_examples`` wrote, in order."""
    return re.findall(r"^% Example \d+: post (\S+)$", tex, flags=re.MULTILINE)


def make_examples(dataset_json: Path, runs: Sequence[Path], post_ids: Sequence[str] | None = None,
                  k: int = MAX_EXAMPLES, *, out: Path = EXAMPLES_FILE) -> str:
    """Write the LaTeX of at most ``k`` masked examples of ``runs`` (module docstring) into ``out``, atomically and
    with LF line ends, and return it. Raises ``ValueError``, writing nothing, for ``k`` outside 1 to
    ``MAX_EXAMPLES``, for other than one or two runs, for a run that cannot give examples (a config that this code does
    not read, or not an explained 3-class run of a word model trained on HateXplain), for runs whose posts or labels
    are not those of ``dataset_json``, for ``post_ids`` empty, with a post twice or with a post that cannot be shown,
    and when no example can be chosen (no post can be shown)."""
    if not 1 <= k <= MAX_EXAMPLES:
        raise ValueError(f"k is {k}: the report shows at most {MAX_EXAMPLES} examples (spec section 7)")
    if not 1 <= len(runs) <= 2:
        raise ValueError(f"{len(runs)} runs given: the examples show one or two runs")
    if len({Path(run).resolve() for run in runs}) != len(runs):
        raise ValueError(f"{runs[0]} is given twice: the examples set a run against another one")
    models = [_model(run) for run in runs]
    raw = dataset.load_posts(Path(dataset_json))
    cache = align.load_cache("word")
    explained = set.intersection(*(set(model.posts) for model in models))
    unknown = sorted(explained - set(raw))
    if unknown:
        raise ValueError(f"the runs explain {len(unknown)} posts that {dataset_json} does not hold (e.g. "
                         f"{unknown[:3]})")
    for model in models:
        differ = sorted(post_id for post_id in model.labels if post_id in raw
                        and model.labels[post_id] != dataset.majority_label(raw[post_id].labels, 3))
        if differ:
            raise ValueError(f"{model.path}'s predictions give {len(differ)} test posts another label than their "
                             f"majority in {dataset_json} (e.g. {differ[:3]}): the run and the dataset do not belong "
                             "together")
    shown = {post_id: _shown(post_id, raw[post_id], cache.get(post_id)) for post_id in sorted(explained)}
    posts = {post_id: post for post_id, post in shown.items() if isinstance(post, _Post)}
    for model in models:
        differ = sorted(post_id for post_id, post in posts.items() if model.posts[post_id].length != len(post.words))
        if differ:
            raise ValueError(f"{model.path}'s explanations score another number of tokens than the words of "
                             f"{len(differ)} posts in the word cache (e.g. {differ[:3]}): the run was explained on "
                             "another cache; explain it again")
    if post_ids is None:
        chosen = _choose(posts, models, k)
        if not chosen:
            raise ValueError(f"no example can be chosen: none of the {len(shown)} posts that every run explains can be "
                             "shown")
    else:
        if not post_ids:
            raise ValueError("no post id given: name the posts to show, or none to have them chosen")
        twice = sorted(post_id for post_id, n in Counter(post_ids).items() if n > 1)
        if twice:
            raise ValueError(f"post ids given twice: {twice}")
        if len(post_ids) > k:
            raise ValueError(f"{len(post_ids)} post ids given for at most {k} examples")
        for post_id in post_ids:
            if post_id not in shown:
                raise ValueError(f"post {post_id} cannot be shown: it is not a toxic test post that every run explains")
            if not isinstance(shown[post_id], _Post):
                raise ValueError(f"post {post_id} cannot be shown: {shown[post_id]}")
        chosen = [(post_id, "chosen by its post id") for post_id in post_ids]
    tex = _latex(chosen, posts, models)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths.write_atomic(out, tex.encode("utf8"))
    return tex


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the report's masked examples (LaTeX) of one or two explained "
                                                 "word-model runs; prints only post ids.")
    parser.add_argument("--runs", nargs="+", type=Path, required=True,
                        help="the run the examples show, then optionally the run it is set against")
    parser.add_argument("--dataset", type=Path, default=paths.data_dir() / "hatexplain" / "dataset.json",
                        help="HateXplain's dataset.json (default: the data directory's)")
    parser.add_argument("--post-ids", nargs="+", default=None, help="show these posts instead of choosing them")
    parser.add_argument("--k", type=int, default=MAX_EXAMPLES, help=f"at most this many examples (1-{MAX_EXAMPLES})")
    parser.add_argument("--out", type=Path, default=EXAMPLES_FILE, help="output file (default %(default)s)")
    args = parser.parse_args(argv)
    try:
        tex = make_examples(args.dataset, args.runs, args.post_ids, args.k, out=args.out)
    except (ValueError, FileNotFoundError) as err:
        print(f"make_examples.py: error: {err}", file=sys.stderr)
        return 1
    chosen = chosen_posts(tex)
    print(f"wrote {args.out}: {len(chosen)} examples, posts {', '.join(chosen) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
