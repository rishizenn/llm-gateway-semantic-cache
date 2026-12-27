"""Checks that catch questions which look alike to the embedding model but need different answers.

Embeddings measure topic more than detail: "enable dark mode" and "disable dark mode" score
about 0.93. These rules compare the small words that flip a question's meaning.
They only ever reject a match, so the worst they can do is cost one extra provider call.
"""
import re


# The model reads at most 256 tokens and ignores the rest, so two long prompts could look identical.
# One character is never more than one token, so 250 characters always fit.
MAX_PROMPT_LENGTH = 250

NEGATIONS = {"not", "no", "never", "without", "cannot", "except", "non"}
OPPOSITES = [
    ("enable", "disable"), ("start", "stop"), ("open", "close"), ("add", "remove"), ("add", "delete"),
    ("create", "delete"), ("create", "remove"), ("install", "uninstall"), ("increase", "decrease"),
    ("increase", "reduce"), ("before", "after"), ("first", "last"), ("advantages", "disadvantages"),
    ("pros", "cons"), ("benefits", "drawbacks"), ("best", "worst"), ("min", "max"),
    ("minimum", "maximum"), ("encrypt", "decrypt"), ("encode", "decode"), ("import", "export"),
    ("upload", "download"), ("lock", "unlock"), ("push", "pull"), ("push", "pop"), ("buy", "sell"),
    ("ascending", "descending"), ("smallest", "largest"), ("shortest", "longest"), ("lowest", "highest"),
    ("fastest", "slowest"), ("oldest", "newest"), ("left", "right"), ("horizontal", "vertical"),
    ("up", "down"), ("on", "off"), ("read", "write"), ("client", "server"), ("legal", "illegal"),
    ("high", "low"), ("gain", "lose"), ("more", "less"), ("most", "least"), ("true", "false"),
    ("cause", "prevent"), ("hot", "cold"), ("inner", "outer"), ("public", "private"),
]
# "Celsius to Fahrenheit" and "Fahrenheit to Celsius" use the same words in a different direction.
DIRECTION = re.compile(r"(?=\b(\w+) (?:to|into|from|than|over) (\w+))")
ROMAN = re.compile(r"\b(?:ii|iii|iv|vi|vii|viii|ix)\b")


def words(text: str) -> set[str]:
    text = text.lower().replace("\u2019", "'").replace("n't", " not")
    return set(re.findall(r"\w+(?:\.\d+)*", text))


def details(text: str) -> tuple:
    """Numbers and non-English words must match exactly; the model handles both poorly."""
    found = words(text)
    return (
        sorted(re.findall(r"\d+(?:\.\d+)*", text)),
        sorted(ROMAN.findall(text.lower())),
        sorted(word for word in found if not word.isascii()),
        bool(found & NEGATIONS),
        sorted(re.findall(r"[+*/=<>%^#]", text)),
    )


def same_details(first: str, second: str) -> bool:
    if details(first) != details(second):
        return False
    directions = set(DIRECTION.findall(second.lower()))
    if any((after, before) in directions for before, after in DIRECTION.findall(first.lower()) if before != after):
        return False
    a, b = words(first), words(second)
    # "Is Python faster than Java?" reversed: the same words in another order can ask the opposite.
    if a == b and re.findall(r"\w+", first.lower()) != re.findall(r"\w+", second.lower()):
        return False
    only_a, only_b = a - b, b - a
    return not any(
        (x in only_a and y in only_b) or (y in only_a and x in only_b) for x, y in OPPOSITES
    )
