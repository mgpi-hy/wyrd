"""
Character-level tokenizer optimized for math chain-of-thought data.

Vocab covers:
  - digits 0-9
  - lowercase a-z (variable names)
  - uppercase A-Z
  - math symbols: + - * / = ( ) . : % ^ ,
  - "mod" as a single token
  - whitespace (space, tab)
  - newline
  - special tokens: PAD, BOS, EOS, UNK

Compatible with the triblock training pipeline: encode() returns list[int],
vocab_size is a plain int, save/load via JSON.

No external dependencies beyond Python stdlib.

Usage:
    python char_tokenizer.py --build
    python char_tokenizer.py --encode "Calculate 347 + 89 = 436"
    python char_tokenizer.py --decode "12 5 8 3"
"""

import json
import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

# Multi-character tokens that should be treated as single units
MULTI_CHAR_TOKENS = ["mod"]

# Single-character tokens
SINGLE_CHAR_TOKENS = (
    [str(d) for d in range(10)]              # digits
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]   # lowercase
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]   # uppercase
    + list("+-*/=().:,%^")                   # math symbols
    + [" ", "\t", "\n"]                      # whitespace
)

# Canonical ordering: specials first, then multi-char, then single-char
_VOCAB_ORDERED = SPECIAL_TOKENS + MULTI_CHAR_TOKENS + SINGLE_CHAR_TOKENS


# ---------------------------------------------------------------------------
# Tokenizer class
# ---------------------------------------------------------------------------

class CharTokenizer:
    """
    Character-level tokenizer with multi-char token support.

    The tokenizer greedily matches the longest token first, so "mod"
    is consumed as one token rather than three characters.
    """

    def __init__(self, vocab: list = None):
        if vocab is None:
            vocab = _VOCAB_ORDERED[:]
        self._vocab = vocab
        self._tok2id = {tok: i for i, tok in enumerate(vocab)}
        self._id2tok = {i: tok for i, tok in enumerate(vocab)}

        self.pad_id = self._tok2id[PAD_TOKEN]
        self.bos_id = self._tok2id[BOS_TOKEN]
        self.eos_id = self._tok2id[EOS_TOKEN]
        self.unk_id = self._tok2id[UNK_TOKEN]

        # Separate multi-char tokens (sorted longest-first for greedy match)
        self._multi = sorted(
            [t for t in vocab if len(t) > 1 and not t.startswith("<")],
            key=len, reverse=True,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def encode(self, text: str) -> list:
        """
        Encode text to a list of integer token ids.

        Greedy tokenization: tries multi-char tokens first, then falls back
        to single characters. Unknown characters map to UNK.
        """
        ids = []
        i = 0
        while i < len(text):
            matched = False
            # Try multi-char tokens (longest-first)
            for tok in self._multi:
                if text[i:i + len(tok)] == tok:
                    ids.append(self._tok2id[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                ids.append(self._tok2id.get(ch, self.unk_id))
                i += 1
        return ids

    def decode(self, tokens: list) -> str:
        """
        Decode a list of integer token ids back to a string.

        Stops at EOS if encountered. Skips PAD tokens.
        Special bracket tokens (PAD, BOS, EOS, UNK) are omitted from output.
        """
        parts = []
        for tok_id in tokens:
            if tok_id == self.eos_id:
                break
            if tok_id == self.pad_id:
                continue
            tok = self._id2tok.get(tok_id, "")
            # Skip BOS/UNK markers in decoded output (they're meta)
            if tok in (BOS_TOKEN, UNK_TOKEN):
                continue
            parts.append(tok)
        return "".join(parts)

    def save(self, path: str):
        """Save vocab to a JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"vocab": self._vocab}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        """Load a tokenizer from a JSON vocab file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])

    @classmethod
    def build_default(cls) -> "CharTokenizer":
        """Construct the default math tokenizer."""
        return cls()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Character-level tokenizer for math data")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true",
                       help="Print full vocab and vocab_size")
    group.add_argument("--encode", type=str, metavar="TEXT",
                       help="Encode a string and print token ids")
    group.add_argument("--decode", type=str, metavar="IDS",
                       help="Decode space-separated integer ids to text")
    p.add_argument("--vocab", type=str, default=None,
                   help="Path to vocab JSON (default: use built-in vocab)")
    args = p.parse_args()

    if args.vocab:
        tok = CharTokenizer.load(args.vocab)
    else:
        tok = CharTokenizer.build_default()

    if args.build:
        print(f"vocab_size: {tok.vocab_size}")
        print("vocab:")
        for i, token in enumerate(tok._vocab):
            print(f"  {i:4d}  {repr(token)}")

    elif args.encode is not None:
        ids = tok.encode(args.encode)
        print(" ".join(str(i) for i in ids))

    elif args.decode is not None:
        try:
            ids = [int(x) for x in args.decode.split()]
        except ValueError:
            print("Error: --decode expects space-separated integers")
            raise SystemExit(1)
        print(tok.decode(ids))


if __name__ == "__main__":
    main()
