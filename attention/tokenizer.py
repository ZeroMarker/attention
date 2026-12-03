"""From-scratch byte-level BPE tokenizer with zero external dependencies.

Base tokens are ``<pad>`` (0), ``<bos>`` (1), ``<eos>`` (2), followed by the
256 raw UTF-8 byte values (3..258). Learned BPE merges start at ID 259.
Because every UTF-8 byte is in the base vocabulary, ``decode(encode(text))``
is lossless on arbitrary Unicode text (English, CJK, symbols) with no ``<unk>``.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class ByteBPETokenizer:
    """Minimal byte-level BPE tokenizer with JSON serialization."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    BYTE_OFFSET = 3
    BASE_VOCAB_SIZE = 259  # 3 special tokens + 256 bytes

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges: list[tuple[int, int]] = list(merges) if merges else []
        self._merge_ranks: dict[tuple[int, int], int] = {
            pair: idx for idx, pair in enumerate(self.merges)
        }
        self._vocab: dict[int, bytes] = {
            self.BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        for idx, (a, b) in enumerate(self.merges):
            self._vocab[self.BASE_VOCAB_SIZE + idx] = self._vocab[a] + self._vocab[b]

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> ByteBPETokenizer:
        """Train BPE merges on ``text`` up to ``vocab_size``."""
        if vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {cls.BASE_VOCAB_SIZE}, got {vocab_size}"
            )
        num_merges = vocab_size - cls.BASE_VOCAB_SIZE
        ids = [b + cls.BYTE_OFFSET for b in text.encode("utf-8")]
        merges: list[tuple[int, int]] = []

        for step in range(num_merges):
            if len(ids) < 2:
                break
            counts = Counter(zip(ids, ids[1:]))
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = cls.BASE_VOCAB_SIZE + step
            ids = cls._replace_pair(ids, pair, new_id)
            merges.append(pair)

        return cls(merges=merges)

    @staticmethod
    def _replace_pair(
        ids: list[int], pair: tuple[int, int], new_id: int
    ) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(ids)
        a, b = pair
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = [b + self.BYTE_OFFSET for b in text.encode("utf-8")]
        while len(ids) >= 2 and self._merge_ranks:
            best_pair: tuple[int, int] | None = None
            best_rank = len(self.merges)
            for pair in zip(ids, ids[1:]):
                rank = self._merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = self._replace_pair(ids, best_pair, self.BASE_VOCAB_SIZE + best_rank)

        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        chunks: list[bytes] = []
        for token_id in ids:
            if token_id < self.BYTE_OFFSET:
                if not skip_special:
                    label = {self.PAD_ID: b"<pad>", self.BOS_ID: b"<bos>", self.EOS_ID: b"<eos>"}[token_id]
                    chunks.append(label)
                continue
            chunk = self._vocab.get(token_id)
            if chunk is not None:
                chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, object]:
        return {"merges": [list(p) for p in self.merges]}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ByteBPETokenizer:
        raw_merges = data.get("merges", [])
        merges = [(int(a), int(b)) for a, b in raw_merges]  # type: ignore[misc]
        return cls(merges=merges)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
