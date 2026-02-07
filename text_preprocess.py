"""
Text preprocessing to improve emotion detection on messy input:
typos, abbreviations, wrong grammar, repeated characters.
"""

import re
from typing import Optional

# Common chat/internet abbreviations -> full form
ABBREV_MAP = {
    "u": "you", "r": "are", "ur": "your", "yr": "your",
    "dont": "don't", "cant": "can't", "wont": "won't", "wouldnt": "wouldn't",
    "couldnt": "couldn't", "shouldnt": "shouldn't", "isnt": "isn't",
    "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
    "doesnt": "doesn't", "didnt": "didn't",
    "im": "i am", "ive": "i have", "ill": "i will", "id": "i would",
    "thats": "that is", "theres": "there is", "theyre": "they are",
    "youre": "you are", "hes": "he is", "shes": "she is", "its": "it is",
    "whos": "who is", "whats": "what is", "wheres": "where is",
    "plz": "please", "pls": "please", "thx": "thanks", "ty": "thank you",
    "omg": "oh my god", "lol": "laughing", "lmao": "laughing",
    "gud": "good", "gr8": "great", "g8": "great", "nite": "night",
    "tho": "though", "thru": "through", "k": "ok",
    "yeah": "yes", "ya": "yes", "yep": "yes", "nope": "no",
    "gonna": "going to", "gotta": "got to", "wanna": "want to",
    "kinda": "kind of", "sorta": "sort of",
    "cuz": "because", "cos": "because", "bc": "because",
    "btw": "by the way", "idk": "i don't know", "tbh": "to be honest",
    "rn": "right now", "atm": "at the moment", "asap": "as soon as possible",
    "hapy": "happy", "sadd": "sad", "angery": "angry", "scard": "scared",
    "surprisd": "surprised", "disgsted": "disgusted",
}


def _reduce_repeated_chars(text: str) -> str:
    """soooo -> so, haaaappy -> happy (max 2 repeated chars)."""
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def _expand_abbreviations(text: str) -> str:
    """Expand common abbreviations (case-insensitive word boundary)."""
    words = text.split()
    result = []
    for w in words:
        lower = w.lower()
        # Strip trailing punctuation for lookup
        stripped = re.sub(r"[^\w]", "", lower)
        if stripped in ABBREV_MAP:
            result.append(ABBREV_MAP[stripped])
        else:
            result.append(w)
    return " ".join(result)


def _spell_correct(text: str) -> str:
    """Fix common typos using pyspellchecker if available."""
    try:
        from spellchecker import SpellChecker
        spell = SpellChecker()
        words = text.split()
        fixed = []
        for w in words:
            # Only correct if it looks like a typo (not in dictionary)
            clean = re.sub(r"[^\w]", "", w.lower())
            if clean and clean not in spell:
                candidates = spell.candidates(clean)
                if candidates:
                    best = spell.correction(clean)
                    if best:
                        # Preserve original case/style
                        fixed.append(best if w.islower() else best.capitalize())
                    else:
                        fixed.append(w)
                else:
                    fixed.append(w)
            else:
                fixed.append(w)
        return " ".join(fixed)
    except ImportError:
        return text


def preprocess(text: str, use_spell_check: bool = True) -> str:
    """
    Normalize text so the model can understand typos, abbreviations, and informal text.

    - Lowercase
    - Reduce repeated characters (soooo -> so)
    - Expand common abbreviations (u -> you, dont -> don't)
    - Optional spell correction
    """
    if not text or not text.strip():
        return ""
    t = text.strip().lower()
    t = _reduce_repeated_chars(t)
    t = _expand_abbreviations(t)
    if use_spell_check:
        t = _spell_correct(t)
    return t
