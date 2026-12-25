"""
Rule-based claim extraction.

Turns free text into atomic claims with explicit structure (subject, predicate,
target, attribute, count, polarity). Nouns are open vocabulary: any word that is
not a known function word, adjective or verb is treated as one. The grammar covers
the sentence shapes image captions use; it is not a general English parser.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from visionguard.schemas import AtomicClaim, ClaimType, Polarity

COLORS = {"red", "blue", "green", "yellow", "black", "white", "brown", "orange", "pink", "purple", "gray"}
ADJECTIVES = {
    "young", "old", "elderly", "tall", "short", "large", "big", "small", "little", "tiny", "huge", "long", "round", "square",
    "wooden", "metal", "metallic", "plastic", "glass", "leather", "marble", "stone", "concrete", "brick", "vintage", "antique",
    "modern", "shiny", "fluffy", "furry", "striped", "wet", "dry", "dirty", "clean", "empty", "full", "open", "closed", "bright",
    "dark", "colorful", "beautiful", "fresh", "ripe", "sliced", "happy", "sad", "asleep", "awake", "bald", "narrow", "wide",
    "crowded", "busy", "grassy", "sandy", "rocky", "paved", "high", "low", "blank", "sharp", "thick", "thin", "heavy", "light",
}
# Nouns when nothing follows ("a traffic light", "the orange"), adjectives otherwise ("a light jacket").
NOUN_OR_ADJECTIVE = {"orange", "light", "glass", "stone", "metal", "brick", "plastic"}
SCENE_WORDS = {"outdoors", "outdoor", "indoors", "indoor", "sunny", "cloudy", "rainy", "snowy", "foggy", "nighttime", "daytime"}
NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
NUMBER_WORDS = {n: w for w, n in NUMBERS.items()}
AT_LEAST = {"several": 3, "many": 3, "multiple": 2, "few": 2, "numerous": 3}

DETERMINERS = {"a", "an", "the", "some", "this", "that", "these", "those", "his", "her", "their", "its", "another", "each", "both", "other"}
BE = {"is", "are", "was", "were", "be", "being", "been", "'s"}
PRONOUNS = {"it", "he", "she", "they"}
FILLERS = {"very", "quite", "also", "there", "really", "just", "together", "away", "visible", "present", "seen", "shown", "located", "currently",
           "up", "down", "out", "off", "back", "around"}
CLAUSE_BREAKS = {",", ";", "while", "as", "but", "who", "which", "whereas", "where"}
# Nouns that talk about the picture, not about something in it.
META = {"image", "picture", "photo", "photograph", "scene", "background", "foreground", "view", "frame", "shot", "side", "middle",
        "center", "distance", "corner", "closeup", "setting", "environment", "day", "weather", "left", "right", "top", "bottom", "front"}
PLURAL_ONLY = {"glasses", "sunglasses", "scissors", "pants", "jeans", "shorts"}
MASS_NOUNS = {"grass", "water", "snow", "sand", "food", "fruit", "luggage", "furniture", "clothing", "bread", "rice", "meat", "dirt", "ice", "broccoli"}
# "a man in a hat" is wearing it, not inside it.
CLOTHES = {"hat", "cap", "helmet", "shirt", "jacket", "coat", "suit", "dress", "uniform", "clothing", "gear", "outfit", "sweater", "vest", "tie",
           "jeans", "pants", "shorts", "glasses", "sunglasses", "wetsuit", "costume", "jersey", "boot", "shoe", "scarf"}
# "a group of people" is about people.
QUANTIFIERS = {"group": 2, "bunch": 2, "pair": 2, "couple": 2, "herd": 2, "flock": 2, "row": 2, "lot": 3, "lots": 3, "number": 2,
               "set": 1, "piece": 1, "slice": 1}

RELATIONS = {
    "to the left of": "left of", "on the left of": "left of", "left of": "left of",
    "to the right of": "right of", "on the right of": "right of", "right of": "right of",
    "on top of": "on", "atop": "on", "on": "on", "in front of": "in front of", "behind": "behind",
    "next to": "next to", "close to": "next to", "beside": "next to", "near": "next to", "by": "next to", "alongside": "next to",
    "underneath": "under", "beneath": "under", "under": "under", "below": "below", "above": "above", "over": "above",
    "inside of": "in", "inside": "in", "in": "in", "within": "in",
}
# Prepositions with no geometric meaning. After a verb they join it ("looking at"); otherwise they end the phrase.
OTHER_PREPOSITIONS = {"at", "to", "through", "across", "along", "against", "of", "for", "from", "into", "onto",
                      "toward", "towards", "between", "among", "during", "before", "after", "outside"}
HAVE = {"has", "have", "having", "had"}

VERBS = {   # finite form -> participle, for captions such as "a man rides a horse"
    v: ing for base, ing in {
        "ride": "riding", "sit": "sitting", "stand": "standing", "hold": "holding", "wear": "wearing", "play": "playing", "walk": "walking",
        "run": "running", "look": "looking", "eat": "eating", "drink": "drinking", "carry": "carrying", "drive": "driving", "fly": "flying",
        "jump": "jumping", "lie": "lying", "lay": "laying", "rest": "resting", "sleep": "sleeping", "hang": "hanging", "talk": "talking",
        "use": "using", "throw": "throwing", "catch": "catching", "kick": "kicking", "hit": "hitting", "swing": "swinging", "climb": "climbing",
        "pull": "pulling", "push": "pushing", "watch": "watching", "cut": "cutting", "cook": "cooking", "read": "reading", "face": "facing",
        "share": "sharing",
        "go": "going", "contain": "containing", "cover": "covering", "smile": "smiling", "surf": "surfing", "lean": "leaning", "graze": "grazing",
    }.items() for v in (base, base + "s", base[:-1] + "ies" if base.endswith("y") else base + "es")
}
VERBS.pop("face"), VERBS.pop("watch"), VERBS.pop("cover")   # far more often nouns in captions
ING_NOUNS = {"building", "painting", "ceiling", "king", "ring", "wing", "string", "thing", "clothing", "evening", "morning", "swing", "spring",
             "railing", "awning", "sibling", "duckling", "icing", "pudding", "wedding", "crossing", "parking", "living", "dining", "dressing"}
ED_NOUNS = {"bed", "shed", "sled", "seed", "weed", "red", "need", "speed"}

IRREGULAR = {"people": "person", "men": "man", "women": "woman", "children": "child", "mice": "mouse", "geese": "goose", "feet": "foot",
             "teeth": "tooth", "sheep": "sheep", "knives": "knife", "leaves": "leaf", "shelves": "shelf", "scissors": "scissors",
             "glasses": "glasses", "skis": "ski", "buses": "bus", "wolves": "wolf", "loaves": "loaf"}
IRREGULAR_PLURAL = {s: p for p, s in IRREGULAR.items()} | {"bus": "buses"}
ENDS_IN_S = ("ss", "us", "is", "tennis", "pants", "jeans", "shorts", "gas")

EXTERNAL = re.compile(
    r"\b(1[5-9]\d\d|20\d\d)\b|\b(photographed|painted|designed|built|written|created|founded|owned|manufactured|taken) (by|in)\b"
    r"|\b(photographer|history of|worth \$?\d|costs?)\b", re.IGNORECASE)
READS = re.compile(
    r"^(?P<who>.*?)\s+(?:that\s+|which\s+)?(?:says|reads|saying|reading|displays|displaying|labell?ed|with the words?)\s+"
    r"(?:\"(?P<q>[^\"]+)\"|(?P<caps>[A-Z0-9][A-Z0-9' ]+)\b)")


def singular(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word.endswith(ENDS_IN_S) or not word.endswith("s"):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    return word[:-1]


def plural(phrase: str) -> str:
    head, _, last = phrase.rpartition(" ")
    if last in IRREGULAR_PLURAL:
        last = IRREGULAR_PLURAL[last]
    elif last.endswith("y") and last[-2:-1] not in "aeiou":
        last = last[:-1] + "ies"
    elif last.endswith(("s", "ch", "sh", "x")):
        last += "es"
    else:
        last += "s"
    return f"{head} {last}".strip()


def with_article(phrase: str) -> str:
    if phrase.split()[-1] in MASS_NOUNS | PLURAL_ONLY:
        return phrase
    return f"{'an' if phrase[:1] in 'aeiou' else 'a'} {phrase}"


@dataclass
class _Noun:
    name: str                       # singular
    is_plural: bool = False
    count: Optional[int] = None
    at_least: bool = False
    adjectives: tuple = ()
    negated: bool = False
    proper: bool = False            # a capitalised name such as "Paris"

    @property
    def the(self) -> str:
        return f"The {plural(self.name) if self.is_plural else self.name}"

    @property
    def verb(self) -> str:
        return "are" if self.is_plural else "is"


class ClaimExtractor:
    def extract_claims(self, response_text: str) -> List[AtomicClaim]:
        self._claims: List[AtomicClaim] = []
        self._entities: Dict[str, str] = {}      # noun -> id of the claim that it exists
        self._subjects: List[_Noun] = []         # carried across sentences to resolve "it"
        for index, sentence in enumerate(split_sentences(response_text)):
            self._sentence = index
            self._pending: List[dict] = []
            self._parse_sentence(sentence)
            for fields in self._pending:         # entities first, so dependencies point backwards
                self._emit(**fields)
        return self._claims

    # -- emitting claims ---------------------------------------------------------------------

    def _emit(self, text: str, type: ClaimType, about: tuple = (), **fields) -> str:
        claim = AtomicClaim(
            claim_id=f"C{len(self._claims) + 1}", text=text, type=type, sentence=self._sentence,
            dependencies=list(dict.fromkeys(self._entities[n] for n in about if n in self._entities)), **fields)
        if all((claim.text, claim.polarity) != (c.text, c.polarity) for c in self._claims):
            self._claims.append(claim)
        return claim.claim_id

    def _later(self, text: str, type: ClaimType, **fields) -> None:
        self._pending.append({"text": text, "type": type, **fields})

    def _introduce(self, noun: _Noun) -> None:
        """An entity was mentioned: claim that it exists, plus its count and adjectives."""
        if noun.name not in self._entities:
            verb = "are" if noun.name in PLURAL_ONLY else "is"
            self._entities[noun.name] = self._emit(f"There {verb} {with_article(noun.name)}.", ClaimType.OBJECT_EXISTENCE, subject=noun.name)
        if noun.count and (noun.count > 1 or noun.is_plural):
            amount = "at least " if noun.at_least else ""
            self._later(f"There are {amount}{NUMBER_WORDS.get(noun.count, noun.count)} {plural(noun.name)}.", ClaimType.OBJECT_COUNT,
                        about=(noun.name,), subject=noun.name, count=noun.count, at_least=noun.at_least)
        elif noun.count == 1:
            self._later(f"There is one {noun.name}.", ClaimType.OBJECT_COUNT, about=(noun.name,), subject=noun.name, count=1)
        for adjective in noun.adjectives:
            self._attribute(noun, adjective)

    def _attribute(self, noun: _Noun, word: str, negated: bool = False) -> None:
        self._later(f"{noun.the} {noun.verb} {'not ' if negated else ''}{word}.",
                    ClaimType.COLOR if word in COLORS else ClaimType.ATTRIBUTE,
                    about=(noun.name,), subject=noun.name, attribute=word, polarity=_polarity(negated))

    def _relate(self, noun: _Noun, predicate: str, target: Optional[_Noun], type: ClaimType, negated: bool = False) -> None:
        if target is not None and target.name == noun.name:
            return
        not_ = "not " if negated else ""
        if predicate == "with":
            have = ("does not have" if negated else "has") if not noun.is_plural else ("do not have" if negated else "have")
            text = f"{noun.the} {have} {with_article(target.name)}."
        elif target is None:
            text = f"{noun.the} {noun.verb} {not_}{predicate}."
        else:
            than = " than" if type == ClaimType.COMPARISON else ""
            the = plural(target.name) if target.is_plural else target.name
            text = f"{noun.the} {noun.verb} {not_}{predicate}{than} the {the}."
        about = (noun.name,) + ((target.name,) if target and not negated else ())
        self._later(text, type, about=about, subject=noun.name, predicate=predicate,
                    target=target.name if target else None, polarity=_polarity(negated))

    # -- parsing -----------------------------------------------------------------------------

    def _parse_sentence(self, sentence: str) -> None:
        reads = READS.search(sentence)
        if reads:
            text = (reads["q"] or reads["caps"]).strip()
            nouns = [n for n in self._nouns(tokenize(reads["who"])) if n.name not in META]
            who = nouns[-1] if nouns else _Noun("sign")
            self._introduce(who)
            self._later(f'{who.the} says "{text}".', ClaimType.OCR_TEXT, about=(who.name,), subject=who.name, attribute=text)
            return
        if EXTERNAL.search(sentence):
            self._later(sentence.strip(), ClaimType.EXTERNAL_KNOWLEDGE)
            return
        self._parse_clause(tokenize(sentence))

    def _nouns(self, tokens: List[str]) -> List[_Noun]:
        found, i = [], 0
        while i < len(tokens):
            noun, j = self._noun_phrase(tokens, i)
            found += [noun] if noun else []
            i = j if noun else i + 1
        return found

    def _parse_clause(self, tokens: List[str]) -> None:
        subjects: List[_Noun] = []
        link: Optional[tuple] = None          # (predicate, type) waiting for its target
        last_link: Optional[tuple] = None     # reused for "a hat and a coat"
        negated = after_be = joined = existential = False
        about_scene = False
        i = 0
        while i < len(tokens):
            token = tokens[i]
            word = token.lower()
            following = tokens[i + 1].lower() if i + 1 < len(tokens) else ""

            if word in ("no", "not", "never", "n't"):
                negated = True
            elif word == "to" and following and not self._noun_phrase(tokens, i + 1)[0]:
                i += 1                           # an infinitive: "ready to go"
            elif word == "without":
                negated, link, after_be = True, ("with", ClaimType.INTERACTION), False
            elif word == "there" and following in BE:
                existential = True
            elif word in BE:
                after_be, joined, link = not existential, False, None
            elif word == "and":
                joined = True
            elif word in CLAUSE_BREAKS or (word == "that" and subjects):
                link, last_link, after_be, joined, negated = None, None, False, word == ",", False
            elif word in PRONOUNS:
                subjects = subjects or self._subjects
            elif word in SCENE_WORDS and (about_scene or not subjects):
                self._later(f"The scene is {'not ' if negated else ''}{word}.", ClaimType.SCENE, attribute=word, polarity=_polarity(negated))
                negated = False
            elif after_be and following == "than" and word.endswith("er"):
                link, after_be = (word, ClaimType.COMPARISON), False
                i += 1
            elif self._is_verb(tokens, i, after_be):
                verb = VERBS.get(word, word)
                after_be, joined, k = False, False, i + 1
                while k < len(tokens) and tokens[k].lower() in FILLERS:
                    k += 1
                nxt = tokens[k].lower() if k < len(tokens) else ""
                if nxt in OTHER_PREPOSITIONS or (nxt == "with" and verb.endswith("ing")):
                    link, i = (f"{verb} {nxt}", ClaimType.INTERACTION), k
                elif self._noun_phrase(tokens, k)[0] and verb.endswith("ing"):
                    link = (verb, ClaimType.INTERACTION)
                else:
                    for s in subjects:
                        self._relate(s, verb, None, ClaimType.ACTION, negated)
                    negated = False
            elif word in RELATIONS:
                link, after_be = (RELATIONS[word], ClaimType.SPATIAL_RELATION), False
            elif word == "with" or word in HAVE:
                link, after_be = ("with", ClaimType.INTERACTION), False
            elif after_be and subjects and self._is_adjective(word) and not self._noun_phrase(tokens, i)[0]:
                for s in subjects:
                    self._attribute(s, word, negated)
            elif word in OTHER_PREPOSITIONS:
                link = None
            else:
                noun, j = self._noun_phrase(tokens, i)
                if noun is None:
                    i += 1
                    continue
                i = j - 1
                noun.negated |= negated and not after_be
                starts_clause = joined and subjects and (last_link or not existential) and self._starts_predicate(tokens, j, noun)
                if noun.name in META:
                    about_scene, link = True, None
                elif after_be and subjects:          # "the man is a chef"
                    for s in subjects:
                        self._later(f"{s.the} {s.verb} {'not ' if negated else ''}{with_article(noun.name)}.", ClaimType.IDENTITY,
                                    about=(s.name,), subject=s.name, attribute=noun.name, polarity=_polarity(negated))
                    after_be = False
                elif noun.proper and link and link[0] in ("in", "at"):
                    for s in subjects:
                        self._later(f"{s.the} {s.verb} in {token}.", ClaimType.EXTERNAL_KNOWLEDGE, about=(s.name,), subject=s.name)
                elif (link or (joined and last_link and not starts_clause)) and subjects:
                    predicate, type_ = link or last_link
                    if predicate == "in" and noun.name.split()[-1] in CLOTHES:
                        predicate, type_ = "wearing", ClaimType.INTERACTION
                    last_link = (predicate, type_)
                    for s in subjects:
                        no_subject = s.negated       # "no cars on the road" denies the relation, not the road
                        if not negated:
                            self._introduce(noun)
                        if no_subject:
                            self._deny(s, predicate, noun)
                        else:
                            self._relate(s, predicate, noun, type_, negated)
                else:
                    subjects = subjects + [noun] if joined and not starts_clause and not last_link else [noun]
                    if not noun.negated:
                        self._introduce(noun)
                    elif not self._has_relation(tokens, j):
                        self._later(f"There is no {noun.name}.", ClaimType.OBJECT_EXISTENCE, subject=noun.name, polarity=Polarity.NEGATIVE)
                    last_link = None
                link, negated, joined = None, False, False
            i += 1
        self._subjects = subjects or self._subjects

    def _deny(self, noun: _Noun, predicate: str, target: _Noun) -> None:
        self._later(f"There is no {noun.name} {predicate} the {target.name}.", ClaimType.SPATIAL_RELATION, about=(target.name,),
                    subject=noun.name, predicate=predicate, target=target.name, polarity=Polarity.NEGATIVE)

    def _has_relation(self, tokens: List[str], i: int) -> bool:
        """Does a relation to a real object (not "in the image") follow?"""
        while i < len(tokens) and tokens[i].lower() in FILLERS:
            i += 1
        if i >= len(tokens) or tokens[i].lower() not in RELATIONS:
            return False
        noun, _ = self._noun_phrase(tokens, i + 1)
        return noun is not None and noun.name not in META

    def _starts_predicate(self, tokens: List[str], i: int, noun: _Noun) -> bool:
        if i >= len(tokens) or (tokens[i].lower() in ("is", "was") and noun.is_plural):
            return False                         # "a man in a hat and boots is ...": the boots are not the subject
        return tokens[i].lower() in BE or tokens[i].lower() in HAVE or self._is_verb(tokens, i, False)

    @staticmethod
    def _is_adjective(word: str) -> bool:
        return word in COLORS or word in ADJECTIVES or (word.endswith("ed") and word not in ED_NOUNS)

    @staticmethod
    def _is_verb(tokens: List[str], i: int, after_be: bool) -> bool:
        word = tokens[i].lower()
        previous = tokens[i - 1].lower() if i else ""
        if previous in DETERMINERS or word in ING_NOUNS:
            return False
        if word.endswith("ing") and len(word) > 4:
            return i > 0
        if word in VERBS:
            return i > 0 and not after_be
        return word.endswith("ed") and word not in ED_NOUNS and i > 0 and (
            i + 1 == len(tokens) or tokens[i + 1].lower() in RELATIONS or tokens[i + 1].lower() in OTHER_PREPOSITIONS or tokens[i + 1].lower() in BE)

    def _noun_phrase(self, tokens: List[str], i: int):
        """Parse [determiner] [number] [adjectives] noun+ at i. Returns (noun or None, next index)."""
        start, count, at_least, adjectives, words = i, None, False, [], []
        first_noun = None
        while i < len(tokens):
            word = tokens[i].lower()
            following = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
            if words:
                if self._is_function_word(word) or self._is_verb(tokens, i, False) or not word[0].isalpha() or (
                        self._is_adjective(word) and word not in NOUN_OR_ADJECTIVE):
                    break
                words.append(word)
            elif word in DETERMINERS or word == "very":
                pass
            elif word in NOUN_OR_ADJECTIVE and tokens[i - 1].lower() not in BE and (
                    not following[:1].isalpha() or self._is_function_word(following) or self._is_verb(tokens, i + 1, False)):
                words.append(word)
            elif word in NUMBERS or word.isdigit():
                count = NUMBERS.get(word) or int(word)
            elif word in AT_LEAST and not count:
                count, at_least = AT_LEAST[word], True
            elif (self._is_adjective(word) or (word.endswith("ing") and word not in ING_NOUNS and i > start)) and (
                    following and not self._is_function_word(following) or following == "and"):
                adjectives.append(word)
            elif word == "and" and adjectives and self._is_adjective(following):
                pass
            elif self._is_function_word(word) or not word[0].isalpha() or self._is_adjective(word) or word in VERBS:
                break
            elif word in QUANTIFIERS and following == "of":
                if QUANTIFIERS[word] > 1:
                    count, at_least = QUANTIFIERS[word], word not in ("pair", "couple")
                i += 1
            elif following in COLORS | ADJECTIVES - NOUN_OR_ADJECTIVE:
                pass                             # an adjective we do not know: "a cute small bench"
            else:
                first_noun = i
                words.append(word)
            i += 1
        if not words:
            return None, start
        last = singular(words[-1])
        name = " ".join(words[:-1] + [last])
        return _Noun(
            name=name, is_plural=last != words[-1] or last in PLURAL_ONLY or bool(count and count > 1), count=count, at_least=at_least,
            adjectives=tuple(a for a in adjectives if a in COLORS or a in ADJECTIVES),
            proper=bool(first_noun) and tokens[first_noun][0].isupper()), i

    @staticmethod
    def _is_function_word(word: str) -> bool:
        return (word in DETERMINERS or word in BE or word in PRONOUNS or word in FILLERS or word in CLAUSE_BREAKS or word in RELATIONS
                or word in OTHER_PREPOSITIONS or word in SCENE_WORDS or word in HAVE or word in ("and", "with", "without", "no", "not", "never", "n't", "than"))


def _polarity(negated: bool) -> Polarity:
    return Polarity.NEGATIVE if negated else Polarity.POSITIVE


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if re.search(r"\w+\W+\w+", s)]


_MULTIWORD = sorted((r for r in RELATIONS if " " in r), key=len, reverse=True)


def tokenize(sentence: str) -> List[str]:
    """Split into words and punctuation, keeping multi-word relations such as "next to" as one token."""
    text = re.sub(r"\bgrey\b", "gray", sentence)
    text = re.sub(r"\bclose[ -]up\b", "closeup", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:for|at) the camera\b", "", text, flags=re.IGNORECASE)      # people look at a camera that is not in the picture
    text = re.sub(r"(\w)n't\b", r"\1 n't", text)
    for phrase in _MULTIWORD:
        text = re.sub(rf"\b{phrase}\b", phrase.replace(" ", "_"), text, flags=re.IGNORECASE)
    return [t.replace("_", " ") for t in re.findall(r"n't|'s\b|[\w-]+|[,;]", text)]
