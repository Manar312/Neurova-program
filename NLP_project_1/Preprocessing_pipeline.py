"""Classical NLP preprocessing for Arabic and English text (no transformers, no deep learning).

Steps: lowercase / normalise -> remove URLs, HTML, mentions, hashtags symbols, digits,
punctuation, emojis -> tokenise -> remove stop-words -> light stemming.
"""
import re

def mark_negation(tokens, negators, window=2):
    """Prefix the `window` tokens after a negation word with NOT_ (classical negation handling)."""
    out, left = [], 0
    for t in tokens:
        if t in negators:
            out.append(t); left = window
        elif left > 0:
            out.append("NOT_" + t); left -= 1
        else:
            out.append(t)
    return out


# ---------------- English ----------------
EN_STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with you
your yours yourself yourselves""".split())
# keep negations: they carry sentiment
EN_STOPWORDS -= {"not", "no", "nor"}

_SUFFIXES = ["ingly", "edly", "ing", "ly", "ed", "ies", "es", "s"]


def english_stem(word):
    """Very small rule-based suffix stripper (classical stemming)."""
    if len(word) <= 3:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if suf == "ies":
                return word[:-3] + "y"
            return word[: -len(suf)]
    return word


def preprocess_english(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)                 # html
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # urls
    text = re.sub(r"n't\b", " not", text)                # negation expansion
    text = re.sub(r"[^a-z\s]", " ", text)                # punctuation, digits, emojis
    tokens = [t for t in text.split() if t not in EN_STOPWORDS and len(t) > 1]
    return " ".join(english_stem(t) if not t.startswith("NOT_") else "NOT_" + english_stem(t[4:]) for t in mark_negation(tokens, {"not", "no", "nor", "never"}))


# ---------------- Arabic ----------------
AR_STOPWORDS = set("""في من على الى إلى عن مع هذا هذه ذلك تلك هو هي هم هن انا أنا نحن انت أنت انتم كان كانت يكون ان إن أن
ما ماذا لماذا كيف اين أين متى الذي التي الذين او أو ثم قد لقد كل بعض هنا هناك حتى اذا إذا لكن بل عند عند لدى
دي ده دا ديه اللي علشان عشان لسه كده يعني""".split())
AR_STOPWORDS -= {"لا", "لم", "لن", "ليس", "مش", "ما"}
AR_STOPWORDS.discard("ما")

_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")  # tashkeel + tatweel
_AR_PREFIXES = ["وال", "بال", "كال", "فال", "ال", "لل"]


def normalize_arabic(text):
    text = _DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)           # elongation: جميييل -> جميل
    return text


def arabic_stem(word):
    """Light stemmer: strip common definite-article prefixes."""
    for p in _AR_PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            return word[len(p):]
    return word


def preprocess_arabic(text):
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = normalize_arabic(text)
    text = re.sub(r"[^\u0621-\u064A\s]", " ", text)      # keep Arabic letters only
    stop = {normalize_arabic(s) for s in AR_STOPWORDS}
    tokens = [t for t in text.split() if t not in stop and len(t) > 1]
    tokens = [arabic_stem(t) for t in tokens]
    return " ".join(mark_negation(tokens, {"لا", "لم", "لن", "ليس", "مش", "ما", "غير"}))


# ---------------- Language-ID preprocessing ----------------
def preprocess_language(text):
    """Light cleaning for language identification: keep letters only, lowercase."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[\d\W_]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_arabic_char(ch):
    return "\u0600" <= ch <= "\u06FF"
