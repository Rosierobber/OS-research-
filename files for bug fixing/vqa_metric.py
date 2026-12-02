"""
vqa_metric.py -- VQA / VizWiz-VQA accuracy, following the official VQA evaluation rules.

Normalisation (punctuation, digit words, articles, contractions) is copied from the official
VQA evaluation script (GT-Vision-Lab/VQA, vqaEval.py).

Accuracy for one prediction against the 10 human answers:
    for each annotator i: acc_i = min(1, (# of the OTHER 9 answers equal to the prediction) / 3)
    accuracy = mean of the 10 acc_i           (leave-one-annotator-out, as in the official metric)

Deliberate difference from the official script: the official code only normalises when the 10
references are not all identical. Here normalisation is ALWAYS applied to both prediction and
references, so "Yes." is not penalised against ten identical "yes". State this in your Methodology.
"""
import re

CONTRACTIONS = {'aint': "ain't",
 'arent': "aren't",
 'cant': "can't",
 'couldve': "could've",
 'couldnt': "couldn't",
 "couldn'tve": "couldn't've",
 "couldnt've": "couldn't've",
 'didnt': "didn't",
 'doesnt': "doesn't",
 'dont': "don't",
 'hadnt': "hadn't",
 "hadnt've": "hadn't've",
 "hadn'tve": "hadn't've",
 'hasnt': "hasn't",
 'havent': "haven't",
 'hed': "he'd",
 "hed've": "he'd've",
 "he'dve": "he'd've",
 'hes': "he's",
 'howd': "how'd",
 'howll': "how'll",
 'hows': "how's",
 "Id've": "I'd've",
 "I'dve": "I'd've",
 'Im': "I'm",
 'Ive': "I've",
 'isnt': "isn't",
 'itd': "it'd",
 "itd've": "it'd've",
 "it'dve": "it'd've",
 'itll': "it'll",
 "let's": "let's",
 'maam': "ma'am",
 'mightnt': "mightn't",
 "mightnt've": "mightn't've",
 "mightn'tve": "mightn't've",
 'mightve': "might've",
 'mustnt': "mustn't",
 'mustve': "must've",
 'neednt': "needn't",
 'notve': "not've",
 'oclock': "o'clock",
 'oughtnt': "oughtn't",
 "ow's'at": "'ow's'at",
 "'ows'at": "'ow's'at",
 "'ow'sat": "'ow's'at",
 'shant': "shan't",
 "shed've": "she'd've",
 "she'dve": "she'd've",
 "she's": "she's",
 'shouldve': "should've",
 'shouldnt': "shouldn't",
 "shouldnt've": "shouldn't've",
 "shouldn'tve": "shouldn't've",
 "somebody'd": 'somebodyd',
 "somebodyd've": "somebody'd've",
 "somebody'dve": "somebody'd've",
 'somebodyll': "somebody'll",
 'somebodys': "somebody's",
 'someoned': "someone'd",
 "someoned've": "someone'd've",
 "someone'dve": "someone'd've",
 'someonell': "someone'll",
 'someones': "someone's",
 'somethingd': "something'd",
 "somethingd've": "something'd've",
 "something'dve": "something'd've",
 'somethingll': "something'll",
 'thats': "that's",
 'thered': "there'd",
 "thered've": "there'd've",
 "there'dve": "there'd've",
 'therere': "there're",
 'theres': "there's",
 'theyd': "they'd",
 "theyd've": "they'd've",
 "they'dve": "they'd've",
 'theyll': "they'll",
 'theyre': "they're",
 'theyve': "they've",
 'twas': "'twas",
 'wasnt': "wasn't",
 "wed've": "we'd've",
 "we'dve": "we'd've",
 'weve': "we've",
 'werent': "weren't",
 'whatll': "what'll",
 'whatre': "what're",
 'whats': "what's",
 'whatve': "what've",
 'whens': "when's",
 'whered': "where'd",
 'wheres': "where's",
 'whereve': "where've",
 'whod': "who'd",
 "whod've": "who'd've",
 "who'dve": "who'd've",
 'wholl': "who'll",
 'whos': "who's",
 'whove': "who've",
 'whyll': "why'll",
 'whyre': "why're",
 'whys': "why's",
 'wont': "won't",
 'wouldve': "would've",
 'wouldnt': "wouldn't",
 "wouldnt've": "wouldn't've",
 "wouldn'tve": "wouldn't've",
 'yall': "y'all",
 "yall'll": "y'all'll",
 "y'allll": "y'all'll",
 "yall'd've": "y'all'd've",
 "y'alld've": "y'all'd've",
 "y'all'dve": "y'all'd've",
 'youd': "you'd",
 "youd've": "you'd've",
 "you'dve": "you'd've",
 'youll': "you'll",
 'youre': "you're",
 'youve': "you've"}

MANUAL_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
              "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = ["a", "an", "the"]
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
         ">", "<", "@", "`", ",", "?", "!"]


def process_punctuation(text):
    out = text
    for p in PUNCT:
        if (p + " " in text or " " + p in text) or (re.search(COMMA_STRIP, text) is not None):
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return PERIOD_STRIP.sub("", out)


def process_digit_article(text):
    words = []
    for w in text.lower().split():
        w = MANUAL_MAP.setdefault(w, w)
        if w not in ARTICLES:
            words.append(w)
    words = [CONTRACTIONS.get(w, w) for w in words]
    return " ".join(words)


def normalize(text):
    text = str(text).replace("\n", " ").replace("\t", " ").strip()
    return process_digit_article(process_punctuation(text))


def _contains(pred_norm, ref_norm):
    """Whole-word/phrase containment (NOT raw substring: 'no' does not match 'nothing' or 'unknown')."""
    if not ref_norm:
        return False
    return re.search(r"(?<!\w)" + re.escape(ref_norm) + r"(?!\w)", pred_norm) is not None


def vqa_accuracy(prediction, references, mode="strict"):
    """
    prediction: str. references: list of the human answer strings (normally 10).
    mode="strict"  : official metric -- normalised prediction must EQUAL a reference answer.
    mode="lenient" : same leave-one-annotator-out formula, but a reference counts as a match if it appears
                     as a whole word/phrase inside the normalised prediction (forgives 'It is cola.' vs 'cola').
    """
    pred = normalize(prediction)
    refs = [normalize(r) for r in references]
    n = len(refs)
    if n == 0:
        return 0.0
    hit = (lambda r: r == pred) if mode == "strict" else (lambda r: _contains(pred, r))
    is_hit = [hit(r) for r in refs]
    total = sum(is_hit)
    accs = []
    for i in range(n):
        matches = total - (1 if is_hit[i] else 0)      # matches among the OTHER n-1 answers
        accs.append(min(1.0, matches / 3.0))
    return sum(accs) / n


if __name__ == "__main__":
    # tiny self-test
    refs = ["night time", "unanswerable", "night time", "unanswerable", "night time cold medicine",
            "night time", "night time", "unanswerable", "night time", "no"]
    print("exact match      :", round(vqa_accuracy("Night time.", refs), 3))
    print("wrong            :", round(vqa_accuracy("aspirin", refs), 3))
    print("article + digits :", round(vqa_accuracy("The two", ["2"] * 10), 3), "(expect 1.0)")
    print("empty prediction :", round(vqa_accuracy("", refs), 3), "(expect 0.0)")
    print("verbose, strict  :", round(vqa_accuracy("It is night time.", refs), 3), "(expect 0.0)")
    print("verbose, lenient :", round(vqa_accuracy("It is night time.", refs, mode="lenient"), 3), "(expect 1.0)")
    print("'no' vs 'nothing':", round(vqa_accuracy("nothing", ["no"] * 10, mode="lenient"), 3), "(expect 0.0)")
