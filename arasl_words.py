"""Member 5 and 6 helpers: merge frame predictions into a letter sequence, and suggest
words from that sequence without any external data.

The lexicon below is hand-written inside this file. It is a demonstration aid, not a
language model: it covers a few dozen common words and nothing else. That limit is
stated in the report and in the dashboard caption.
"""

import re
from difflib import SequenceMatcher

# Letters in the dataset, in the order the team uses.
LETTERS = ("ain al aleff bb dal dha dhad fa gaaf ghain ha haa jeem kaaf khaa la laam meem "
           "nun ra saad seen sheen ta taa thaa thal toot waw ya yaa zay").split()
LETTER_SET = set(LETTERS)

# Arabic word -> its letters in the dataset's class labels.
LEXICON = {
    "بيت": ["bb", "yaa", "ta"],
    "باب": ["bb", "al", "bb"],
    "كتاب": ["kaaf", "ta", "al", "bb"],
    "قلم": ["gaaf", "laam", "meem"],
    "سلام": ["seen", "laam", "al", "meem"],
    "سلام عليكم": ["seen", "laam", "al", "meem"],
    "ماء": ["meem", "al"],
    "يد": ["ya", "dal"],
    "عين": ["ain", "yaa", "nun"],
    "شمس": ["sheen", "meem", "seen"],
    "قمر": ["gaaf", "meem", "ra"],
    "ليل": ["la", "ya", "la"],
    "نهار": ["nun", "ha", "al", "ra"],
    "ورد": ["waw", "ra", "dal"],
    "زهر": ["zay", "ha", "ra"],
    "طالب": ["toot", "al", "la", "bb"],
    "معلم": ["meem", "ain", "la", "meem"],
    "جامعة": ["jeem", "al", "meem", "ain", "ta"],
    "مدرسة": ["meem", "dal", "ra", "seen", "ta"],
    "حاسوب": ["ha", "al", "seen", "waw", "bb"],
    "هاتف": ["ha", "al", "ta", "fa"],
    "سماء": ["seen", "meem", "al"],
    "أرض": ["aleff", "ra", "dhad"],
    "نور": ["nun", "waw", "ra"],
    "ظلام": ["dha", "la", "al", "meem"],
    "صديق": ["saad", "dal", "ya", "gaaf"],
    "أهل": ["aleff", "ha", "la"],
    "خير": ["khaa", "ya", "ra"],
    "شكرا": ["sheen", "kaaf", "ra", "al"],
    "مرحبا": ["meem", "ra", "ha", "bb", "al"],
    "رجل": ["ra", "jeem", "la"],
    "امرأة": ["al", "meem", "ra", "aleff", "ta"],
    "طريق": ["toot", "ra", "ya", "gaaf"],
    "مدينة": ["meem", "dal", "ya", "nun", "ta"],
    "بيت كبير": ["bb", "yaa", "ta"],
    "علم": ["ain", "la", "meem"],
    "عمل": ["ain", "meem", "la"],
    "أمل": ["aleff", "meem", "la"],
    "غداء": ["ghain", "dal", "al"],
    "طعام": ["toot", "ain", "al", "meem"],
    "لبن": ["la", "bb", "nun"],
    "خبز": ["khaa", "bb", "zay"],
    "فاكهة": ["fa", "al", "kaaf", "ha", "ta"],
    "ورق": ["waw", "ra", "gaaf"],
    "رسالة": ["ra", "seen", "al", "la", "ta"],
    "سؤال": ["seen", "waw", "al", "la"],
    "جواب": ["jeem", "waw", "al", "bb"],
}


def merge_frame_predictions(frames, min_run=3, confidence=None):
    """Turn per-frame predictions into a letter sequence.

    A letter is accepted only when at least `min_run` consecutive frames agree, which
    removes flicker between neighbouring letters. Optionally a confidence floor is
    applied first, so low-confidence frames are dropped instead of voted on.
    """
    if confidence is not None:
        frames = [f for f in frames if f["confidence"] >= confidence]
    sequence, run_letter, run_len = [], None, 0
    for f in frames:
        letter = f["letter"]
        if letter == run_letter:
            run_len += 1
            continue
        if run_letter is not None and run_len >= min_run:
            sequence.append(run_letter)
        run_letter, run_len = letter, 1
    if run_letter is not None and run_len >= min_run:
        sequence.append(run_letter)
    return sequence


def parse_sequence(text):
    """Split free text into class labels.

    Accepts spaces, commas, semicolons, slashes, pipes and dashes as separators, so a
    sequence pasted out of the video tab ("seen, laam, al") works the same as
    "seen laam al". Returns (letters, unknown_tokens) so the caller can say exactly what
    was ignored instead of silently dropping it.
    """
    tokens = [t.strip(".").lower() for t in re.split(r"[\s,;/|\\\-]+", str(text or ""))]
    letters, unknown = [], []
    for tok in tokens:
        if not tok:
            continue
        if tok in LETTER_SET:
            letters.append(tok)
        else:
            unknown.append(tok)
    return letters, unknown


def lexicon_entries():
    """One entry per distinct letter sequence.

    The hand-written list repeats a sequence on purpose ("سلام" and "سلام عليكم" both
    spell the same letters), and "بيت"/"بيت كبير" do too. Ranking without removing the
    repeats shows the same letters twice, which reads as two different candidates. The
    shortest label for a sequence is kept.
    """
    best = {}
    for word, seq in LEXICON.items():
        key = tuple(seq)
        if key not in best or len(word) < len(best[key][0]):
            best[key] = (word, seq)
    return [{"word": w, "letters": s} for w, s in best.values()]


def _score(query, candidate):
    """Prefix agreement first, then overall similarity, both on the letter sequence."""
    if not query or not candidate:
        return 0.0
    prefix = 0
    for a, b in zip(query, candidate):
        if a != b:
            break
        prefix += 1
    prefix_score = prefix / max(len(query), len(candidate))
    similarity = SequenceMatcher(None, query, candidate).ratio()
    length_penalty = 1.0 - abs(len(query) - len(candidate)) / max(len(query), len(candidate))
    return 0.6 * prefix_score + 0.3 * similarity + 0.1 * length_penalty


def alignment(query, candidate):
    """Per-position agreement, used to show why a word was suggested."""
    width = max(len(query), len(candidate))
    marks = []
    for i in range(width):
        a = query[i] if i < len(query) else None
        b = candidate[i] if i < len(candidate) else None
        marks.append(a is not None and b is not None and a == b)
    return marks


def _row(query, word, seq, below_threshold=False):
    marks = alignment(query, seq)
    return {
        "word": word,
        "letters": " ".join(seq),
        "score": round(_score(query, seq), 3),
        "exact": list(query) == list(seq),
        "letters_in_place": sum(marks),
        "length": len(seq),
        "marks": marks,
        "below_threshold": below_threshold,
    }


def suggest_words(letters, max_results=5, min_score=0.35, include_below=False):
    """Rank the small lexicon against an estimated letter sequence.

    With include_below=True the nearest entries are returned even when they score under
    min_score, flagged as below threshold, so an empty result can still show the closest
    words instead of nothing.
    """
    query = [str(l).lower() for l in letters]
    if not query:
        return []
    rows = [_row(query, e["word"], e["letters"]) for e in lexicon_entries()]
    rows.sort(key=lambda r: (-r["score"], r["length"]))
    keep = [r for r in rows if r["score"] >= min_score]
    if not keep and include_below:
        keep = rows[:max_results]
        for r in keep:
            r["below_threshold"] = True
    return keep[:max_results]


def describe_limits():
    return {
        "lexicon_size": len(LEXICON),
        "distinct_sequences": len(lexicon_entries()),
        "letters": len(LETTERS),
        "note": ("hand-written demonstration lexicon, no external data and no language model; "
                 "it cannot generalise beyond the words listed here"),
    }
