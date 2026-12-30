"""The upstream's language rule, transcribed, and what it does when it runs.

The upstream's ``acemusic/lm/conditions.py`` decides the DiT's language line
with three rules, in order:

1. lyrics with no words outside their ``[section]`` tags are an
   instrumental, and an instrumental is ``zxx``;
2. otherwise the plan's first language code wins;
3. otherwise the lyrics' own language is classified by ``py3langid``,
   restricted to the upstream's ``TRAINING_LANGUAGES``.

This script transcribes that file's rule **verbatim**, including rule three
with the real ``py3langid`` (``py3langid==0.4.0``), and writes what each
case produces.  It exists because rule three is where the engine and the
upstream have to agree, and because rule three turns out to be **dead code**
in the pinned release:

    ValueError: Unknown language code(s): {'nb'}

``py3langid``'s model has no ``nb`` class (it has ``no`` and ``nn``), and
``set_languages`` refuses a code the model does not know, so the upstream
raises before it classifies anything.  A song whose plan carries no language
therefore fails on the upstream too -- with an unhandled ``ValueError``
rather than a language.

The dump is one line per case: the language code, or ``!`` followed by the
exception's type and message when the rule raises.

```bash
python tools/oracle/ace_music/reference_language.py \
  --cases tools/oracle/ace_music/language_cases.json \
  --dump /tmp/languages.txt
```

The cases are the upstream's own ``acemusic/data/examples.json`` (the 200
prompts) plus the hand-written edge cases in ``language_cases.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: The upstream's `TRAINING_LANGUAGES`, in its order.
TRAINING_LANGUAGES = (
    "en",
    "es",
    "pt",
    "ja",
    "fr",
    "ru",
    "ko",
    "de",
    "it",
    "tr",
    "id",
    "pl",
    "th",
    "hi",
    "sv",
    "vi",
    "ar",
    "he",
    "nl",
    "zh",
    "nb",
    "uk",
    "el",
    "tl",
    "fi",
    "hu",
    "cs",
    "hr",
    "da",
    "ca",
    "ro",
    "ms",
    "fa",
    "sr",
    "pa",
    "bn",
    "af",
    "ta",
    "az",
    "sk",
    "sw",
    "zu",
    "lv",
    "te",
    "bg",
    "lt",
    "kk",
    "is",
    "ur",
    "la",
)

#: The upstream's `dit_language` drops every bracketed span.
_SECTION_TAG = re.compile(r"\[[^\]]*\]")

#: The plan's placeholders: the upstream treats them as "no language".
_PLACEHOLDERS = ("unknown", "und", "zxx", "None", "none", "null", "N/A")

_IDENTIFIER = None


def _identifier():
    """The upstream's `_identifier`: py3langid, restricted to the training languages.

    The upstream builds the identifier once and restricts it once.  Here the
    restriction is made per case, so that every case sees the same failure
    instead of only the first one: the upstream's identifier keeps all 142
    classes when the restriction raises, and the next call would classify
    over languages the upstream never meant to allow.
    """
    global _IDENTIFIER
    if _IDENTIFIER is None:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier

        _IDENTIFIER = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    _IDENTIFIER.set_languages(list(TRAINING_LANGUAGES))
    return _IDENTIFIER


def dit_language(planned, lyrics: str) -> str:
    """The upstream's `dit_language`, with the `py3langid` fallback included."""
    words = _SECTION_TAG.sub(" ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in _PLACEHOLDERS:
        return first
    return _identifier().classify(words)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--examples", type=Path, help="the upstream's examples.json")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.examples:
        examples = json.loads(args.examples.read_text(encoding="utf-8"))
        for example in examples:
            cases.append(
                {
                    "id": example.get("id"),
                    "vocal_language": example.get("language"),
                    "lyrics": example.get("lyrics", ""),
                }
            )
    lines = []
    for case in cases:
        try:
            language = dit_language(case.get("vocal_language"), case.get("lyrics", ""))
            lines.append(language)
        except Exception as error:  # the upstream's own failure
            lines.append(f"!{type(error).__name__}: {error}")
    args.dump.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} cases written to {args.dump}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
