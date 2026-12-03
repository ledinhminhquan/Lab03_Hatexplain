"""Timing of the video script: spoken syllables, pace, BERT reserves and margin of each block (ruling R-P58 (a)).

``python scripts/video_timing.py [--script PATH] [--reading-copy DIR]`` reads ``docs/video/script.md`` (or ``PATH``)
and prints, for each timed block, its span, the seconds reserved in it for pending BERT items, its spoken syllables
and its pace; then the total, the reserves, the transitions, the margin and the ``[có thể bỏ]`` total. It exits 1 when
a limit of the plan fails (each failure printed), and 0 otherwise. ``--reading-copy DIR`` also writes, for each part,
a reading copy that holds its spoken text only (``phan_<n>.md``).

The script. A block starts at a line ``**[mm:ss–mm:ss] Slide N — title.**`` (``HEADER``) and runs to the next block
or to a heading outside a fenced code block (whose lines are the block's text, a line that starts with ``#`` too); its
part is the nearest heading ``### Phần ...`` above it. Its spoken text leaves out the stage
directions ``*(...)*``, the source notes ``(nguồn: ...)``, the BERT markers ``[chờ kết quả GPU]`` (``PENDING``) and the
team markers ``[nhóm điền: ...]``, except those of a name that the presenter reads (``NAME``). The marker
``[có thể bỏ]`` (``DROPPABLE``) is not read either: the sentence it opens, up to its full stop, can be dropped without
losing a rubric item. The BERT reserves are the rows (slide, item, seconds) of the table whose header is
``RESERVE_HEADER``, one row per pending marker of that slide. A block's span holds its reserves, so that filling in a
BERT result moves no time stamp; its pace is taken over the span less its reserves.

The count, as the presenters read and never fewer (``syllables``): a Vietnamese word is one syllable; an acronym is read
letter by letter (W three syllables, any other letter one), a name in camel case by its parts (BiRNN: Bi, R, N, N); a
number as Vietnamese reads it in full (128: một trăm hai mươi tám; 2021: hai nghìn không trăm hai mươi mốt), with its
sign, "phẩy" and its decimals digit by digit (as the script's conventions read them), "phần trăm", and the longer
reading where a dot may also be a thousands dot (20.148); three digits after a space are a thousands group (24 783);
an interval [a, b] adds "từ ... đến", a time mm:ss "phút" and "giây"; a name that the team fills in and the presenter
reads, a presenter's name or the group's number (``NAME``: a team marker whose words say so, in any case and wording:
"tên" as in ``[nhóm điền: họ tên ...]``, "họ và tên" or "tên ...", or "số nhóm" as in ``[nhóm điền: số nhóm]``; or
``(điền)`` in the scripts before ruling R-P68), counts ``NAME_SYLLABLES``; an English word counts its vowel groups,
split where two vowels are read apart (bias, video), less a silent final e, unless ``LEXICON`` gives its syllables.

The limits (``check``): every block at most ``MAX_PACE`` syllables per minute of speech; the blocks, BERT reserves
included, at most ``MAX_BLOCKS``; with ``TRANSITIONS`` for the hand-overs, a margin of at least ``MIN_MARGIN`` under
the assignment's ``LIMIT``; the ``[có thể bỏ]`` sentences at least ``MIN_DROPPABLE`` at ``MAX_PACE``; the blocks
contiguous from 00:00; as many reserve rows on each slide as it has pending markers; no markup that would hide
speech from the count (``unclosed``): a source note that never closes, or a stage direction without its two ends; no
line that starts with ``#`` in a block's span: one inside the block (a code block's), or a heading that cuts the block
short, with text after it before the next block; and no code block that never closes, which would hold every later
block.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from hxrepro.cli import tolerant_console

SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "video" / "script.md"

LIMIT = 30 * 60  # the assignment's maximum length of the video, in seconds
MAX_BLOCKS = 27 * 60 + 30  # every block, the BERT reserves included
TRANSITIONS = 45  # the hand-overs between the five presenters and the slide changes
MIN_MARGIN = 90
MAX_PACE = 155  # syllables per minute of speech, in every block
MIN_DROPPABLE = 60  # seconds that the [có thể bỏ] sentences take at MAX_PACE
NAME_SYLLABLES = 4  # a name that the team fills in (NAME): a presenter's full name, or the group's number

HEADER = re.compile(r"^\*\*\[(\d\d):(\d\d)–(\d\d):(\d\d)\] Slide (\d+) — (.+?)\*\*$")
PART = re.compile(r"^### (Phần .+)$")
RESERVE_HEADER = "| Slide | Mục BERT còn chờ | Giây dự trữ |"
PENDING = "[chờ kết quả GPU]"
DROPPABLE = "[có thể bỏ]"
TEAM = re.compile(r"\[nhóm điền:[^\]]*\]")
# A name that the team fills in and the presenter reads: a team marker whose words name a presenter's name or the
# group's number ("tên": họ tên, họ và tên, tên ...; "số nhóm"), in any case, or "(điền)", the blank of the scripts
# before ruling R-P68 (e93fc7d's among them). Any wording of a name counts, so that the count is never fewer.
NAME = re.compile(r"\[nhóm điền:[^\]]*\b(?:tên|số nhóm)\b[^\]]*\]|\(điền\)", re.IGNORECASE)
STAGE = re.compile(r"(?<!\\)\*\(.*?\)\*")  # a stage direction (an escaped \*( opens none)
STAGE_ENDS = re.compile(r"(?<!\\)\*\(|\)\*")  # the two ends of a stage direction (an escaped \*( is no direction)
SOURCE = "(nguồn:"
SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")
# A fence of a Markdown code block: three backticks or tildes or more, after any indentation (as
# scripts/report_tables.py reads it). A code block's lines are text, a line that starts with "#" too.
FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")

# Syllables of words that the rules below would misread: names, terms read as words, abbreviations read as words.
LEXICON = {
    "arxiv": 2, "attn": 3, "bert": 1, "colab": 2, "core": 1, "davidson": 3,
    "ekphrasis": 3, "eraser": 3, "github": 2, "glove": 1, "hatexplain": 3, "hxrepro": 4, "lime": 1, "mathew": 2,
    "readme": 2, "sep": 1, "wordpiece": 2, "ce": 2, "cpu": 3, "gpu": 3, "id": 2, "ids": 2, "json": 2, "jsonl": 3,
    "sklearn": 3, "scikit": 2, "url": 3, "utf": 3, "via": 2, "yaml": 2, "idea": 3, "area": 3,
}
GREEK = {"λ": 2, "τ": 1, "α": 2, "β": 2, "γ": 2, "μ": 1, "σ": 2, "Σ": 2}  # lam-đa, tau, an-pha, ...
SYMBOLS = {"=": 1, "≤": 4, "≥": 4, "≈": 2, "→": 1, "×": 1, "·": 1, "&": 1, "+": 1, "-": 1, "−": 1, "/": 1, "–": 1}
VIETNAMESE = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
# A Vietnamese syllable written without diacritics (theo, chia, giao, khoa, quy): one syllable however its vowels run.
VN_SYLLABLE = re.compile(r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
                         r"(?:oai|oay|oeo|uya|uyu|uye|ai|ao|au|ay|eo|ia|iu|oa|oe|oi|ua|ui|uy|[aeiouy])"
                         r"(?:ng|nh|ch|[cmnpt])?")
INTERVAL = re.compile(r"\[\s*[+\-−]?\d[\d.,]*\s*,\s*[+\-−]?\d[\d.,]*\s*\]")
TOKEN = re.compile(
    r"(?P<time>(?<![\d:.,])\d{1,2}:\d\d(?![\d:]))"
    r"|(?P<grouped>(?<![\d.,])[+\-−]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d.,]))"
    r"|(?P<number>(?<![\d.,])[+\-−]?\d+(?:[.,]\d+)*%?)"
    r"|(?P<greek>[λταβγμσΣ])(?P<star>\\?\*)?"
    r"|(?P<word>[^\W\d_]+)"
    r"|(?P<dot>(?<=[^\W\d_])\.(?=[^\W\d_]))"
    r"|(?P<symbol>(?<=\s)[+\-−](?=\s)|[=≤≥≈→×·&/–])"  # a lone sign; "trên" for a slash, "đến" for a dash
)


def clock(seconds: int) -> str:
    """``mm:ss``, as the time stamps of the script."""
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def duration(seconds: int) -> str:
    """``m:ss``, as the durations of the script's tables."""
    return f"{seconds // 60}:{seconds % 60:02d}"


def _integer(n: int) -> int:
    """Syllables of ``n`` read in full (một trăm lẻ năm, hai nghìn không trăm hai mươi mốt)."""
    if n < 10:
        return 1
    if n < 100:
        return (1 if n < 20 else 2) + (n % 10 > 0)  # mười (lăm) | hai mươi (mốt)
    if n < 1000:
        rest = n % 100
        return 2 + (0 if rest == 0 else 2 if rest < 10 else _integer(rest))  # một trăm (lẻ năm)
    for size in (10 ** 9, 10 ** 6, 1000):  # tỷ, triệu, nghìn
        if n >= size:
            high, low = divmod(n, size)
            count = _integer(high) + 1
            if low:
                count += _integer(low) if low >= 100 else 2 + (2 if low < 10 else _integer(low))  # không trăm (lẻ)
            return count
    raise AssertionError(n)


def _number(token: str) -> int:
    count = 0
    if token[0] in "+-−":  # cộng, âm
        count, token = 1, token[1:]
    if token.endswith("%"):  # phần trăm
        count, token = count + 2, token[:-1]
    groups = re.split(r"[.,]", token)
    if len(groups) == 1:
        return count + _integer(int(token))
    as_integer = _integer(int("".join(groups))) if all(len(group) == 3 for group in groups[1:]) else 0
    if len(groups) == 2:  # không phẩy không hai chín: the decimals digit by digit
        return count + max(_integer(int(groups[0])) + 1 + len(groups[1]), as_integer)
    return count + max(sum(_integer(int(group)) for group in groups) + len(groups) - 1, as_integer)  # 2.5.1


def _letters(word: str) -> int:
    return sum(3 if letter in "wW" else 1 for letter in word)


def _apart(word: str, i: int) -> bool:
    """Whether the vowels ``word[i]`` and ``word[i + 1]`` are read as two syllables."""
    pair, before, after = word[i:i + 2], word[i - 1:i], word[i + 2:i + 3]
    if pair == "ia" or pair == "eo":  # bias, via, ratio; video
        return True
    if pair == "io":  # ratio, radio; not -tion, -sion
        return not (before in ("t", "s", "c", "g", "x") and after == "n")
    if pair in ("ua", "ue"):  # actual, fluent; not quality, guess, value
        return before not in ("q", "g") and i + 2 < len(word)
    if pair == "ie":  # gradient, science; not tie
        return i + 2 < len(word)
    return False


def _english(word: str) -> int:
    word = re.sub(r"y(?=[aeiou])", "j", word)  # y before a vowel is a consonant (yes, layer)
    count = 0
    for group in re.finditer(r"[aeiouy]+", word):
        count += 1 + sum(_apart(word, i) for i in range(group.start(), group.end() - 1))
    silent = (word.endswith("e") and count > 1 and len(word) > 2 and word[-2] not in "aeiouy"
              and not (word[-2] == "l" and word[-3] not in "aeiouy"))  # cache, hate; not table, example
    return max(count - silent, 1)


def _word(word: str) -> int:
    lower = word.lower()
    if lower in LEXICON:
        return LEXICON[lower]
    if VIETNAMESE.search(word):
        return 1
    if len(word) > 1 and word.isupper():
        return _letters(word)
    if re.search(r"[a-z][A-Z]", word):  # BiRNN, PyTorch: its parts
        return sum(_word(part) for part in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", word))
    if not re.search(r"[aeiouy]", lower):  # hx, kl, csv
        return _letters(lower)
    if VN_SYLLABLE.fullmatch(lower):
        return 1
    return _english(lower)


def syllables(text: str) -> int:
    """The syllables of ``text`` read aloud (see the module docstring)."""
    count = NAME_SYLLABLES * len(NAME.findall(text)) + 2 * len(INTERVAL.findall(text))  # a name; từ ... đến
    for match in TOKEN.finditer(NAME.sub(" ", text)):
        kind = match.lastgroup if match.lastgroup != "star" else "greek"
        value = match.group(kind)
        if kind == "time":
            minutes, seconds = value.split(":")
            count += _integer(int(minutes)) + 1 + _integer(int(seconds)) + 1  # phút, giây
        elif kind == "grouped":
            count += _number(re.sub(r"[ \u00a0\u202f]", "", value))
        elif kind == "number":
            count += _number(value)
        elif kind == "greek":
            count += GREEK[value] + (1 if match.group("star") else 0)  # λ* = lam-đa sao
        elif kind == "word":
            count += _word(value)
        elif kind == "dot":  # result.json: chấm
            count += 1
        else:
            count += SYMBOLS[value]
    return count


def _source_note_end(text: str, begin: int) -> int | None:
    """The index of the parenthesis that closes the source note opening at ``text[begin]`` (``(nguồn: ...)``, which
    may hold parentheses of its own), or ``None`` when it never closes."""
    depth = 0
    for end in range(begin, len(text)):
        depth += {"(": 1, ")": -1}.get(text[end], 0)
        if depth == 0:
            return end
    return None


def _without_sources(text: str) -> str:
    """``text`` without its source notes ``(nguồn: ...)``; a note that never closes drops the rest of ``text``
    (``unclosed`` names it)."""
    out, start = [], 0
    while (begin := text.find(SOURCE, start)) >= 0:
        end = _source_note_end(text, begin)
        out.append(text[start:begin])
        start = len(text) if end is None else end + 1
    return " ".join("".join(out + [text[start:]]).split())


def unclosed(text: str) -> list[str]:
    """The markup of ``text`` that would hide speech from the count, one line each: a source note whose parentheses
    never close (``_without_sources`` would drop the rest of the block), a stage direction ``*(`` that a second one
    follows before its ``)*`` or that the text ends inside (``STAGE`` would drop the speech up to a later ``)*``), and
    a ``)*`` that closes no direction."""
    text, problems, start = " ".join(text.split()), [], 0
    while (begin := text.find(SOURCE, start)) >= 0:
        end = _source_note_end(text, begin)
        if end is None:
            problems.append(f"a source note that never closes: {text[begin:begin + 40]}...")
            break
        start = end + 1
    open_at = None
    for end in STAGE_ENDS.finditer(text):
        if end.group(0) == ")*" and open_at is None:
            problems.append(f"a stage direction closed but never opened: ...{text[max(end.start() - 40, 0):end.end()]}")
        elif end.group(0) != ")*" and open_at is not None:
            problems.append(f"a stage direction opened but never closed: {text[open_at:open_at + 40]}...")
        open_at = end.start() if end.group(0) != ")*" else None
    if open_at is not None:
        problems.append(f"a stage direction opened but never closed: {text[open_at:open_at + 40]}...")
    return problems


def _readable(text: str) -> str:
    """What a presenter reads of ``text``, markers aside: no stage direction, source note, team marker or code quote;
    the marker of a name that the team fills in (``NAME``) stays, since the presenter reads the name."""
    text = TEAM.sub(lambda marker: marker[0] if NAME.fullmatch(marker[0]) else " ",
                    STAGE.sub(" ", " ".join(text.split())))
    return _without_sources(text).replace("`", "").replace("\\*", "*")


def spoken(text: str) -> str:
    """The text of a block as it is read aloud (``_readable`` without the BERT and droppable markers)."""
    return " ".join(_readable(text).replace(PENDING, " ").replace(DROPPABLE, " ").split())


def droppable(text: str) -> list[str]:
    """The sentences of ``text`` that ``[có thể bỏ]`` opens, each ending at its full stop (or where the text ends)."""
    sentences = []
    for part in _readable(text).replace(PENDING, " ").split(DROPPABLE)[1:]:
        end = SENTENCE_END.search(part)
        sentences.append(" ".join(part[:end.end() if end else len(part)].split()))
    return sentences


@dataclass
class Block:
    """A timed block of the script: its span in seconds from the start, its slide, part and raw text, the seconds
    reserved in its span for its pending BERT items, and the heading that cut it short (``cut``: a heading that ended
    it with text after it before the next block's header, text that no block counts), if any."""
    start: int
    end: int
    slide: str
    title: str
    part: str
    text: str
    reserve: int = 0
    cut: str | None = None

    @property
    def seconds(self) -> int:
        return self.end - self.start

    @property
    def speech_seconds(self) -> int:
        return self.seconds - self.reserve

    @property
    def syllables(self) -> int:
        return syllables(spoken(self.text))

    @property
    def pending(self) -> int:
        return self.text.count(PENDING)

    @property
    def droppable_syllables(self) -> int:
        return sum(syllables(sentence) for sentence in droppable(self.text))

    @property
    def pace(self) -> float:
        """Syllables per minute of speech."""
        return self.syllables / self.speech_seconds * 60 if self.speech_seconds > 0 else float("inf")


@dataclass
class Timing:
    """The blocks of a script and its BERT reserves (slide, item, seconds), and the line that opens a code block that
    never closes (``open_fence``), if any: every line after it is in that code block, a block's header too."""
    blocks: list[Block]
    reserves: list[tuple[str, str, int]]
    open_fence: str | None = None

    @property
    def total(self) -> int:
        return sum(block.seconds for block in self.blocks)

    @property
    def margin(self) -> int:
        return LIMIT - self.total - TRANSITIONS

    @property
    def syllables(self) -> int:
        return sum(block.syllables for block in self.blocks)

    @property
    def droppable_syllables(self) -> int:
        return sum(block.droppable_syllables for block in self.blocks)

    @property
    def droppable_seconds(self) -> float:
        return self.droppable_syllables / MAX_PACE * 60


def _reserves(lines: list[str]) -> list[tuple[str, str, int]]:
    if RESERVE_HEADER not in lines:
        return []
    rows = []
    for line in lines[lines.index(RESERVE_HEADER) + 2:]:
        if not line.startswith("|"):
            break
        slide, item, seconds = (cell.strip() for cell in line.strip().strip("|").split("|"))
        rows.append((slide, item, int(seconds)))
    return rows


def _closes(line: str, fence: str) -> bool:
    """Whether ``line`` closes the code block that ``fence`` opened: the same character, at least as many, nothing
    after (as ``scripts/report_tables.py`` reads it)."""
    match = FENCE.match(line)
    return bool(match) and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not line[match.end():].strip()


def timing(text: str) -> Timing:
    """The blocks of the script ``text`` and its BERT reserves; each block holds the reserves of its slide.

    A block runs from its header to the next header or heading outside a code block: the lines of a fenced code block
    are the block's text, a line that starts with "#" too. When text follows the heading that ended a block, before
    the next block's header, that heading cut the block short (``Block.cut``: the heading before that text). After the
    last block it counts only for a heading deeper than ``##`` that is no part heading, and only when no heading of
    level 1 or 2 came between the end of the block and that text: the section that follows the blocks starts at a
    level-2 heading, with text of its own, which may open with deeper headings of its own (a question, its answer)."""
    lines = text.splitlines()
    reserves = _reserves(lines)
    blocks, part, current, fence, opened = [], "", None, None, None
    ended, heading, cut = None, None, None  # the block a heading ended; the latest heading; the one text came after
    shallow = False  # whether a heading of level 1 or 2 came after the block that ended, before any text
    for line in lines:
        header = HEADER.match(line) if fence is None else None
        if header:
            if ended is not None and cut is not None:  # text between the heading and this block, in no block
                ended.cut = cut
            ended, cut, shallow = None, None, False
            a, b, c, d, slide, title = header.groups()
            reserve = sum(seconds for row_slide, _, seconds in reserves if row_slide == slide)
            current = Block(int(a) * 60 + int(b), int(c) * 60 + int(d), slide, title, part, "", reserve)
            blocks.append(current)
        elif fence is None and line.startswith("#"):
            ended = current if current is not None else ended
            current, heading = None, line
            shallow = shallow or (ended is not None and cut is None and not line.startswith("###"))
            match = PART.match(line)
            part = match.group(1) if match else part
        else:
            if fence is None:
                opening = FENCE.match(line)
                fence, opened = (opening[1], line) if opening else (None, None)
            elif _closes(line, fence):
                fence = None
            if current is not None:
                current.text += line + "\n"
            elif ended is not None and cut is None and line.strip():
                cut = heading
    if ended is not None and cut is not None and not shallow and cut.startswith("###") and not PART.match(cut):
        ended.cut = cut  # no later header came: a heading deeper than ## ended the last block, with text after it
    return Timing(blocks, reserves, opened if fence is not None else None)


def check(plan: Timing) -> list[str]:
    """The limits that ``plan`` breaks, one line each; none when every limit holds."""
    failures = [] if plan.open_fence is None else [
        f"a code block that never closes, opened by {plan.open_fence[:60]}: every line after it is in it, the header "
        "of each later block too"]
    if not plan.blocks:
        return [*failures, "no timed block found"]
    expected = 0
    for block in plan.blocks:
        if block.start != expected:
            failures.append(f"slide {block.slide} starts at {clock(block.start)}, where the blocks before it end at "
                            f"{clock(expected)}")
        expected = block.end
        if block.pace > MAX_PACE:
            failures.append(f"slide {block.slide}: {block.syllables} syllables in {block.speech_seconds} s of speech, "
                            f"{block.pace:.1f} per minute (at most {MAX_PACE})")
        rows = sum(1 for slide, _, _ in plan.reserves if slide == block.slide)
        if rows != block.pending:
            failures.append(f"slide {block.slide}: {block.pending} pending BERT item(s), {rows} reserve row(s)")
        failures += [f"slide {block.slide}: {problem}" for problem in unclosed(block.text)]
        failures += [f"slide {block.slide}: a line that starts with # inside the block (in a code block): {line[:60]}"
                     for line in block.text.splitlines() if line.startswith("#")]
        if block.cut is not None:
            failures.append(f"slide {block.slide}: the heading {block.cut[:60]} cuts the block short: the text after "
                            "it, up to the next block, is in no block's count")
    slides = {block.slide for block in plan.blocks}
    failures += [f"slide {slide}: a BERT reserve, but no block" for slide, _, _ in plan.reserves if slide not in slides]
    if plan.total > MAX_BLOCKS:
        failures.append(f"the blocks take {duration(plan.total)}, more than {duration(MAX_BLOCKS)}")
    if plan.margin < MIN_MARGIN:
        failures.append(f"the margin under {duration(LIMIT)} is {duration(max(plan.margin, 0))}, less than "
                        f"{duration(MIN_MARGIN)}")
    if plan.droppable_seconds < MIN_DROPPABLE:
        failures.append(f"the {DROPPABLE} sentences take {plan.droppable_seconds:.0f} s at {MAX_PACE} per minute, "
                        f"less than {MIN_DROPPABLE} s")
    return failures


def report(plan: Timing) -> str:
    """The table of the blocks (span, seconds, reserve, speech, syllables, pace), then the totals."""
    lines = [f"{'span':<11} {'slide':>5} {'secs':>5} {'reserve':>7} {'speech':>6} {'syll.':>5} {'/min':>6}  title"]
    for block in plan.blocks:
        lines.append(f"{clock(block.start)}-{clock(block.end)} {block.slide:>5} {block.seconds:>5} {block.reserve:>7} "
                     f"{block.speech_seconds:>6} {block.syllables:>5} {block.pace:>6.1f}  Slide {block.slide} — "
                     f"{block.title}")
    reserved = sum(seconds for _, _, seconds in plan.reserves)
    listed = "; ".join(f"slide {slide} {seconds} s" for slide, _, seconds in plan.reserves) or "none"
    lines += [
        f"blocks: {len(plan.blocks)}, {plan.syllables} syllables; total {duration(plan.total)} (at most "
        f"{duration(MAX_BLOCKS)}), of which BERT reserves {duration(reserved)} ({listed})",
        f"transitions {duration(TRANSITIONS)}; margin {duration(max(plan.margin, 0))} under {duration(LIMIT)} "
        f"(at least {duration(MIN_MARGIN)})",
        f"{DROPPABLE}: {plan.droppable_syllables} syllables, {plan.droppable_seconds:.0f} s at {MAX_PACE} per minute "
        f"(at least {MIN_DROPPABLE} s)",
    ]
    return "\n".join(lines)


def write_reading_copy(plan: Timing, out_dir: Path) -> list[Path]:
    """One file per part, ``phan_<n>.md``: each block's time stamp and slide, then the words its presenter reads (the
    BERT and droppable markers kept, so that the presenter sees them)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for number, part in enumerate(dict.fromkeys(block.part for block in plan.blocks), 1):
        lines = [f"# {part}", ""]
        for block in (block for block in plan.blocks if block.part == part):
            title = block.title.replace("`", "").replace("\\*", "*")
            lines += [f"[{clock(block.start)}–{clock(block.end)}] Slide {block.slide} — {title}", "",
                      _readable(block.text), ""]
        path = out_dir / f"phan_{number}.md"
        path.write_bytes("\n".join(lines).encode("utf8"))  # LF on every system
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--script", type=Path, default=SCRIPT, help="the video script (default: %(default)s)")
    parser.add_argument("--reading-copy", type=Path, metavar="DIR",
                        help="also write a reading copy of each part into DIR (a temporary folder)")
    args = parser.parse_args(argv)
    tolerant_console()  # a piped Windows console is cp1252, and the titles are Vietnamese
    plan = timing(args.script.read_text(encoding="utf8"))
    print(report(plan))
    if args.reading_copy:
        for path in write_reading_copy(plan, args.reading_copy):
            print(f"reading copy: {path}")
    failures = check(plan)
    for failure in failures:
        print(f"limit failed: {failure}")
    print(f"{len(failures)} limit(s) failed" if failures else "every limit holds")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
