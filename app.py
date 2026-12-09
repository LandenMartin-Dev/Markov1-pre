#!/usr/bin/env python3
"""
Subword Markov CLI (app.py)
===========================
A standalone, zero-dependency Python runner for models exported from
Subword Markov Composer (`model.json`).

Features:
  - Full compatibility with `model.json` (BPE tokenizer + corpus token IDs).
  - Option 1: O(T) Variable-Order Suffix Array with binary-search matching.
  - Option 2: 512-Token Recency & IDF + Skip-Window PMI Topic Cache.
  - Autoregressive sampling with Temperature, Top-K, Top-P, and Repetition Penalty.
  - CLI flags (`--temp`, `--top-k`, `--top-p`, `--rep-penalty`, `--delay`, etc.).
  - Interactive `>>> ` prompt with live `/commands` (`/temp`, `/topk`, `/topp`,
    `/rep`, `/tokens`, `/delay`, `/inspect`, `/params`, `/help`, `/quit`).
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

# Enable arrow-key history editing in interactive terminals when available
try:
    import readline  # noqa: F401
except ImportError:
    pass


# ==============================================================================
# 1. BYTE-PAIR ENCODING (BPE) SUBWORD TOKENIZER
# ==============================================================================
class BPETokenizer:
    """
    SentencePiece-style Byte-Pair Encoding tokenizer matching the browser model.
    Uses '▁' (U+2581) to preserve word-leading whitespace losslessly.
    """

    DOC_TOKEN = "<|doc|>"
    WORD_PREFIX = "▁"
    PRETOKEN_PATTERN = re.compile(
        r"\n+|[ \t]*[A-Za-zÀ-ÖØ-öø-ÿ0-9]+|[ \t]*[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]+|[ \t]+"
    )

    def __init__(self) -> None:
        self.merges: List[Tuple[str, str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.vocab: List[str] = []
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.reset_vocab()

    def reset_vocab(self) -> None:
        """Clears vocabulary and merge tables, registering the document separator."""
        self.merges = []
        self.merge_ranks.clear()
        self.vocab = []
        self.token_to_id.clear()
        self.id_to_token.clear()
        self.add_token(self.DOC_TOKEN)

    def add_token(self, token: str) -> int:
        """Adds a subtoken to the vocabulary if unseen and returns its integer ID."""
        if token not in self.token_to_id:
            token_id = len(self.vocab)
            self.vocab.append(token)
            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token
        return self.token_to_id[token]

    def pre_tokenize(self, text: str) -> List[str]:
        """Splits raw text into word-prefixed chunks so encoding is reversible."""
        if not text:
            return []
        chunks = self.PRETOKEN_PATTERN.findall(text)
        return [chunk.replace(" ", self.WORD_PREFIX) for chunk in chunks]

    def encode(self, text: str) -> List[str]:
        """Encodes a prompt or text string into subword tokens using learned merges."""
        pre_tokens = self.pre_tokenize(text)
        output: List[str] = []

        for pt in pre_tokens:
            syms = list(pt)
            for sym in syms:
                self.add_token(sym)

            while len(syms) >= 2:
                best_rank = float("inf")
                best_idx = -1

                for i in range(len(syms) - 1):
                    rank = self.merge_ranks.get((syms[i], syms[i + 1]))
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_idx = i

                if best_idx == -1:
                    break

                left_target = syms[best_idx]
                right_target = syms[best_idx + 1]
                merged = left_target + right_target
                next_syms: List[str] = []
                i = 0
                while i < len(syms):
                    if (
                        i < len(syms) - 1
                        and syms[i] == left_target
                        and syms[i + 1] == right_target
                    ):
                        next_syms.append(merged)
                        i += 2
                    else:
                        next_syms.append(syms[i])
                        i += 1
                syms = next_syms

            output.extend(syms)

        return output

    def decode(self, tokens: List[str]) -> str:
        """Decodes a list of subword tokens back into human-readable prose."""
        joined = "".join(tok for tok in tokens if tok != self.DOC_TOKEN)
        return joined.replace(self.WORD_PREFIX, " ")

    def to_json(self) -> Dict[str, object]:
        """Serializes BPE merges and vocabulary to a JSON-compatible dictionary."""
        return {
            "merges": [[l, r, m] for (l, r, m) in self.merges],
            "vocab": list(self.vocab),
        }

    def from_json(self, data: Dict[str, object]) -> None:
        """Restores BPE merges and vocabulary from an exported model dictionary."""
        self.reset_vocab()
        vocab_list = data.get("vocab")
        if isinstance(vocab_list, list):
            for tok in vocab_list:
                if isinstance(tok, str):
                    self.add_token(tok)

        merges_list = data.get("merges")
        if isinstance(merges_list, list):
            for idx, entry in enumerate(merges_list):
                if isinstance(entry, list) and len(entry) == 3:
                    left, right, merged = str(entry[0]), str(entry[1]), str(entry[2])
                    self.merges.append((left, right, merged))
                    self.merge_ranks[(left, right)] = idx
                    self.add_token(merged)


# ==============================================================================
# 2. SUBWORD MARKOV ENGINE (OPTION 1 SUFFIX ARRAY + OPTION 2 TOPIC CACHE)
# ==============================================================================
class SubwordMarkovChain:
    """
    Pure statistical language model combining:
      - Option 1: Variable-Order Suffix Array for O(log T) longest-suffix matching.
      - Option 2: 512-Token Recency & IDF + Skip-Window PMI Topic Cache.
    """

    def __init__(self, context_window: int = 512, max_suffix_order: int = 4) -> None:
        self.tokenizer = BPETokenizer()
        self.context_window = context_window
        self.max_suffix_order = max_suffix_order
        self.corpus_tokens: List[str] = []
        self.suffix_array: List[int] = []
        self.start_states: List[List[str]] = []
        self.unigram_counts: Dict[str, int] = {}
        self.idf_map: Dict[str, float] = {}
        self.pmi_associations: Dict[str, Dict[str, float]] = {}

    def build_statistical_indexes(self) -> None:
        """Builds the O(T) Suffix Array, Unigram counts, IDF, and Skip-Window PMI."""
        n = len(self.corpus_tokens)
        doc_tok = self.tokenizer.DOC_TOKEN
        self.unigram_counts.clear()
        self.idf_map.clear()
        self.pmi_associations.clear()

        if n == 0:
            self.suffix_array = []
            return

        # 1. Collect valid suffix starting offsets and unigram frequencies
        valid_starts: List[int] = []
        for i, tok in enumerate(self.corpus_tokens):
            if tok == doc_tok:
                continue
            valid_starts.append(i)
            self.unigram_counts[tok] = self.unigram_counts.get(tok, 0) + 1

        # 2. Option 1: Sort suffix positions lexicographically up to depth 24
        max_compare_depth = 24
        tokens = self.corpus_tokens
        valid_starts.sort(
            key=lambda pos: tuple(
                tokens[pos + k] if pos + k < n else doc_tok
                for k in range(max_compare_depth)
            )
        )
        self.suffix_array = valid_starts

        # 3. Option 2: Inverse Document Frequency (IDF) across 64-token segments
        chunk_size = 64
        num_chunks = max(1, math.ceil(n / chunk_size))
        doc_freq: Dict[str, int] = {}
        for c in range(num_chunks):
            start = c * chunk_size
            end = min(n, start + chunk_size)
            seen_in_chunk = set()
            for i in range(start, end):
                tok = tokens[i]
                if tok != doc_tok and tok not in seen_in_chunk:
                    seen_in_chunk.add(tok)
                    doc_freq[tok] = doc_freq.get(tok, 0) + 1

        for tok in self.unigram_counts:
            df = doc_freq.get(tok, 0)
            self.idf_map[tok] = math.log((num_chunks + 1) / (df + 1)) + 0.5

        # 4. Option 2: Skip-Window Co-Occurrence & Pointwise Mutual Information (PMI)
        skip_radius = 18
        total_tokens = max(1, len(valid_starts))
        pair_counts: Dict[str, Dict[str, int]] = {}

        for i in range(n):
            tok_a = tokens[i]
            if tok_a == doc_tok:
                continue
            if self.idf_map.get(tok_a, 0.0) < 0.75:
                continue

            map_a = pair_counts.setdefault(tok_a, {})
            end = min(n, i + skip_radius + 1)
            for j in range(i + 1, end):
                tok_b = tokens[j]
                if tok_b == doc_tok:
                    break
                if tok_b == tok_a:
                    continue
                map_a[tok_b] = map_a.get(tok_b, 0) + 1
                map_b = pair_counts.setdefault(tok_b, {})
                map_b[tok_a] = map_b.get(tok_a, 0) + 1

        for tok_a, neighbors in pair_counts.items():
            count_a = max(1, self.unigram_counts.get(tok_a, 1))
            pmi_map: Dict[str, float] = {}
            for tok_b, co_count in neighbors.items():
                if co_count < 2:
                    continue
                count_b = max(1, self.unigram_counts.get(tok_b, 1))
                pmi = math.log((co_count * total_tokens) / (count_a * count_b * skip_radius))
                if pmi > 0.1:
                    pmi_map[tok_b] = min(3.5, pmi)
            if pmi_map:
                self.pmi_associations[tok_a] = pmi_map

    def _compare_suffix(self, pos: int, pattern: List[str]) -> int:
        """Compares corpus suffix at `pos` against `pattern` (-1, 0, or 1)."""
        n = len(self.corpus_tokens)
        doc_tok = self.tokenizer.DOC_TOKEN
        for k, pat_tok in enumerate(pattern):
            corpus_tok = self.corpus_tokens[pos + k] if pos + k < n else doc_tok
            if corpus_tok != pat_tok:
                return -1 if corpus_tok < pat_tok else 1
        return 0

    def find_suffix_range(self, pattern: List[str]) -> Tuple[int, int]:
        """Binary searches the suffix array for [lo, hi) matching `pattern`."""
        sa = self.suffix_array
        m = len(sa)
        if m == 0 or not pattern:
            return (0, 0)

        lo, hi = 0, m
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._compare_suffix(sa[mid], pattern) < 0:
                lo = mid + 1
            else:
                hi = mid
        start = lo

        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._compare_suffix(sa[mid], pattern) <= 0:
                lo = mid + 1
            else:
                hi = mid
        return (start, lo)

    def compute_suffix_probs(
        self, window_tokens: List[str]
    ) -> Tuple[Dict[str, float], int, int]:
        """
        Option 1: Variable-Order Suffix Array Matching.
        Finds the longest matching suffix (from `max_suffix_order` down to 1)
        and blends follower probabilities with geometric decay (0.45).
        """
        doc_tok = self.tokenizer.DOC_TOKEN
        n = len(self.corpus_tokens)
        effective_max = min(self.max_suffix_order, len(window_tokens))
        decay = 0.45

        blended: Dict[str, float] = {}
        max_matched_order = 0
        matched_orders_count = 0

        for length in range(effective_max, 0, -1):
            suffix = window_tokens[len(window_tokens) - length :]
            if doc_tok in suffix:
                continue

            lo, hi = self.find_suffix_range(suffix)
            if hi <= lo:
                continue

            next_counts: Dict[str, int] = {}
            total_next = 0
            for idx in range(lo, hi):
                next_pos = self.suffix_array[idx] + length
                if next_pos < n:
                    next_tok = self.corpus_tokens[next_pos]
                    if next_tok != doc_tok:
                        next_counts[next_tok] = next_counts.get(next_tok, 0) + 1
                        total_next += 1

            if total_next > 0:
                if max_matched_order == 0:
                    max_matched_order = length
                step_weight = decay ** matched_orders_count
                matched_orders_count += 1

                for tok, cnt in next_counts.items():
                    ml = cnt / total_next
                    blended[tok] = blended.get(tok, 0.0) + ml * step_weight

        if not blended:
            for tok, cnt in self.unigram_counts.items():
                blended[tok] = float(cnt)

        total_prob = sum(blended.values())
        if total_prob > 0:
            for tok in blended:
                blended[tok] /= total_prob

        return blended, max_matched_order, matched_orders_count

    def compute_topic_cache_scores(
        self, window_tokens: List[str]
    ) -> Tuple[Dict[str, float], List[Tuple[str, float]]]:
        """
        Option 2: Scans up to 512 subtokens in `window_tokens` with exponential
        recency decay and IDF weighting to build a topic cache and PMI boost map.
        """
        length = len(window_tokens)
        if length == 0:
            return {}, []

        decay_rate = 0.0045
        topic_weights: Dict[str, float] = {}

        for i, tok in enumerate(window_tokens):
            idf = self.idf_map.get(tok, 0.5)
            if idf < 0.85:
                continue
            distance = length - 1 - i
            recency = math.exp(-decay_rate * distance)
            topic_weights[tok] = topic_weights.get(tok, 0.0) + recency * idf

        sorted_topics = sorted(topic_weights.items(), key=lambda x: x[1], reverse=True)[:14]

        boost_scores: Dict[str, float] = {}
        for topic_tok, t_weight in sorted_topics:
            boost_scores[topic_tok] = boost_scores.get(topic_tok, 0.0) + 0.35 * t_weight
            pmi_neighbors = self.pmi_associations.get(topic_tok)
            if pmi_neighbors:
                for assoc_tok, pmi_val in pmi_neighbors.items():
                    boost_scores[assoc_tok] = (
                        boost_scores.get(assoc_tok, 0.0) + 0.28 * t_weight * pmi_val
                    )

        return boost_scores, sorted_topics[:5]

    def sample_next_distribution(
        self,
        history_tokens: List[str],
        temperature: float = 0.85,
        top_k: int = 20,
        top_p: float = 0.90,
        repetition_penalty: float = 1.15,
        topic_cache_weight: float = 0.65,
    ) -> Tuple[List[Dict[str, object]], int, List[Tuple[str, float]]]:
        """
        Combines Option 1 (Suffix Array) and Option 2 (512-Token Topic Cache)
        with Repetition Penalty, Temperature, Top-K, and Top-P nucleus filtering.
        """
        window_tokens = history_tokens[-self.context_window :]
        suffix_probs, max_matched_order, _ = self.compute_suffix_probs(window_tokens)

        if topic_cache_weight > 0.0 and self.context_window > 4:
            boost_scores, active_topics = self.compute_topic_cache_scores(window_tokens)
        else:
            boost_scores, active_topics = {}, []

        recent_penalty_set = set(window_tokens[-36:])
        safe_temp = max(0.05, temperature)

        candidates: List[Dict[str, object]] = []
        for tok, base_prob in suffix_probs.items():
            logit = math.log(max(1e-12, base_prob))
            topic_boost = boost_scores.get(tok, 0.0)
            if topic_boost > 0.0 and topic_cache_weight > 0.0:
                logit += topic_cache_weight * topic_boost

            if repetition_penalty > 1.0 and tok in recent_penalty_set:
                logit = (
                    logit * repetition_penalty
                    if logit < 0.0
                    else logit / repetition_penalty
                )

            scaled_logit = logit / safe_temp
            candidates.append(
                {
                    "token": tok,
                    "base_prob": base_prob,
                    "topic_boost": topic_boost,
                    "scaled_logit": scaled_logit,
                    "prob": 0.0,
                    "kept": False,
                }
            )

        if not candidates:
            return [], max_matched_order, active_topics

        max_logit = max(float(c["scaled_logit"]) for c in candidates)
        exp_sum = 0.0
        for c in candidates:
            p = math.exp(float(c["scaled_logit"]) - max_logit)
            c["prob"] = p
            exp_sum += p

        for c in candidates:
            c["prob"] = (
                float(c["prob"]) / exp_sum
                if exp_sum > 0.0
                else 1.0 / len(candidates)
            )

        candidates.sort(key=lambda c: float(c["prob"]), reverse=True)

        k_limit = min(top_k, len(candidates)) if top_k > 0 else len(candidates)
        cumulative_p = 0.0
        kept_sum = 0.0

        for i, c in enumerate(candidates):
            p = float(c["prob"])
            if i < k_limit and (i == 0 or cumulative_p < top_p):
                c["kept"] = True
                cumulative_p += p
                kept_sum += p
            else:
                c["kept"] = False

        for c in candidates:
            if c["kept"]:
                c["prob"] = float(c["prob"]) / kept_sum if kept_sum > 0.0 else 1.0

        return candidates, max_matched_order, active_topics

    @staticmethod
    def pick_sampled_token(candidates: List[Dict[str, object]]) -> Optional[str]:
        """Draws one token from the renormalized Top-K / Top-P nucleus."""
        kept = [c for c in candidates if c["kept"]]
        if not kept:
            return None
        r = random.random()
        acc = 0.0
        for c in kept:
            acc += float(c["prob"])
            if r <= acc:
                return str(c["token"])
        return str(kept[-1]["token"])

    def resolve_seed_tokens(self, seed_text: str) -> List[str]:
        """Encodes user seed text with BPE or chooses a random corpus opening."""
        trimmed = (seed_text or "").strip()
        if trimmed:
            encoded = self.tokenizer.encode(" " + trimmed)
            if encoded:
                return encoded

        if self.start_states:
            return list(random.choice(self.start_states))

        doc_tok = self.tokenizer.DOC_TOKEN
        fallback = [t for t in self.corpus_tokens if t != doc_tok]
        if fallback:
            idx = random.randint(0, max(0, len(fallback) - 3))
            return fallback[idx : idx + 3]
        return []

    def load_model_file(self, filepath: str) -> None:
        """Loads `model.json` exported from the browser app and rebuilds indexes."""
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if (
            not isinstance(payload, dict)
            or "tokenizer" not in payload
            or not isinstance(payload.get("corpusTokenIds"), list)
        ):
            raise ValueError(f"Invalid model JSON structure in '{filepath}'.")

        self.tokenizer.from_json(payload["tokenizer"])

        ctx_win = payload.get("contextWindow")
        if isinstance(ctx_win, (int, float)):
            self.context_window = min(512, max(1, int(round(ctx_win))))

        max_suf = payload.get("maxSuffixOrder")
        if isinstance(max_suf, (int, float)):
            self.max_suffix_order = min(16, max(2, int(round(max_suf))))

        self.start_states = []
        self.corpus_tokens = []
        for raw_id in payload["corpusTokenIds"]:
            if isinstance(raw_id, int) and raw_id in self.tokenizer.id_to_token:
                self.corpus_tokens.append(self.tokenizer.id_to_token[raw_id])

        doc_tok = self.tokenizer.DOC_TOKEN
        current_doc: List[str] = []
        for tok in self.corpus_tokens:
            if tok == doc_tok:
                if current_doc:
                    self.start_states.append(current_doc[: min(6, len(current_doc))])
                    current_doc = []
            else:
                current_doc.append(tok)
        if current_doc:
            self.start_states.append(current_doc[: min(6, len(current_doc))])

        self.build_statistical_indexes()

    def save_model_file(self, filepath: str) -> None:
        """Saves the active model to `model.json` compatible with the web app."""
        corpus_token_ids = [
            self.tokenizer.token_to_id.get(tok, 0) for tok in self.corpus_tokens
        ]
        payload = {
            "version": 2,
            "engine": "SubwordMarkovOption1And2",
            "contextWindow": self.context_window,
            "maxSuffixOrder": self.max_suffix_order,
            "tokenizer": self.tokenizer.to_json(),
            "corpusTokenIds": corpus_token_ids,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


# ==============================================================================
# 3. TERMINAL STREAMING GENERATOR & INTERACTIVE REPL
# ==============================================================================
class MarkovCLI:
    """Manages generation parameters, live token streaming, and `/commands`."""

    def __init__(self, chain: SubwordMarkovChain, args: argparse.Namespace) -> None:
        self.chain = chain
        self.model_path: str = args.model
        self.temp: float = args.temp
        self.top_k: int = args.top_k
        self.top_p: float = args.top_p
        self.rep_penalty: float = args.rep_penalty
        self.max_tokens: int = args.tokens
        self.delay_ms: int = args.delay
        self.topic_cache: float = args.topic_cache
        self.show_subwords: bool = args.subwords
        self.last_tokens: List[str] = []
        self.last_topics: List[Tuple[str, float]] = []

    def format_token_piece(self, token: str) -> str:
        """Converts a single BPE subtoken into printable console characters."""
        if token == self.chain.tokenizer.DOC_TOKEN:
            return ""
        text = token.replace(self.chain.tokenizer.WORD_PREFIX, " ")
        if self.show_subwords:
            return f"{text}|"
        return text

    def generate(self, seed_text: str = "") -> str:
        """Generates and streams a passage starting from `seed_text`."""
        if not self.chain.suffix_array:
            print("[error] Model has no indexed tokens. Load a valid model.json file.")
            return ""

        seed_tokens = self.chain.resolve_seed_tokens(seed_text)
        tokens = list(seed_tokens)

        # Print the initial seed tokens cleanly without leading extra space
        seed_rendered = "".join(self.format_token_piece(t) for t in seed_tokens).lstrip(" ")
        sys.stdout.write(seed_rendered)
        sys.stdout.flush()

        delay_sec = max(0.0, self.delay_ms / 1000.0)
        latest_topics: List[Tuple[str, float]] = []

        try:
            while len(tokens) < self.max_tokens:
                candidates, _, active_topics = self.chain.sample_next_distribution(
                    tokens,
                    temperature=self.temp,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    repetition_penalty=self.rep_penalty,
                    topic_cache_weight=self.topic_cache,
                )
                latest_topics = active_topics
                next_tok = self.chain.pick_sampled_token(candidates)
                if next_tok is None:
                    break

                tokens.append(next_tok)
                piece = self.format_token_piece(next_tok)
                if piece:
                    sys.stdout.write(piece)
                    sys.stdout.flush()

                if delay_sec > 0.0:
                    time.sleep(delay_sec)
        except KeyboardInterrupt:
            # Allow Ctrl+C to stop a slow generation mid-stream without exiting the CLI
            sys.stdout.write(" [stopped]")

        sys.stdout.write("\n")
        sys.stdout.flush()

        self.last_tokens = tokens
        self.last_topics = latest_topics
        return self.chain.tokenizer.decode(tokens).strip()

    def print_params(self) -> None:
        """Displays current sampling hyperparameters and model stats."""
        vocab_size = max(0, len(self.chain.tokenizer.vocab) - 1)
        suffix_count = len(self.chain.suffix_array)
        print(
            f"  model       : {self.model_path} ({vocab_size} BPE tokens, {suffix_count} suffix states)\n"
            f"  temp        : {self.temp:.2f}\n"
            f"  top-k       : {self.top_k if self.top_k > 0 else '0 (off)'}\n"
            f"  top-p       : {self.top_p:.2f}\n"
            f"  rep-penalty : {self.rep_penalty:.2f}\n"
            f"  tokens      : {self.max_tokens}\n"
            f"  window      : {self.chain.context_window} tok (max suffix lock: {self.chain.max_suffix_order})\n"
            f"  topic-cache : {self.topic_cache:.2f}\n"
            f"  delay       : {self.delay_ms} ms/tok\n"
            f"  subwords    : {'on' if self.show_subwords else 'off'}"
        )

    @staticmethod
    def print_help() -> None:
        """Prints available slash commands."""
        print(
            "Commands:\n"
            "  /temp <float>       Set sampling temperature (e.g. /temp 0.75)\n"
            "  /topk <int>         Set Top-K cutoff, 0 = off (e.g. /topk 20)\n"
            "  /topp <float>       Set Top-P nucleus threshold (e.g. /topp 0.90)\n"
            "  /rep <float>        Set repetition penalty (e.g. /rep 1.15)\n"
            "  /tokens <int>       Set max subtokens to generate (e.g. /tokens 160)\n"
            "  /window <int>       Set context window 1..512 (e.g. /window 512)\n"
            "  /suffix <int>       Set max suffix lock 2..16 (e.g. /suffix 4)\n"
            "  /topic <float>      Set IDF topic cache weight (e.g. /topic 0.65)\n"
            "  /delay <ms>         Set token delay in ms, 0 = instant (e.g. /delay 0)\n"
            "  /subwords           Toggle subword boundary markers (|)\n"
            "  /topics             Show active 512-token IDF topics from last run\n"
            "  /inspect [seed]     Inspect next-subtoken probabilities for a seed\n"
            "  /load <model.json>  Load another JSON model file\n"
            "  /save <model.json>  Save active model to JSON\n"
            "  /params             Show active parameters and model statistics\n"
            "  /help               Show this help message\n"
            "  /quit               Exit the CLI"
        )

    def inspect_seed(self, seed_text: str) -> None:
        """Prints the top next-subtoken candidates and probabilities for `seed_text`."""
        tokens = (
            self.chain.resolve_seed_tokens(seed_text)
            if seed_text.strip()
            else (self.last_tokens or self.chain.resolve_seed_tokens(""))
        )
        candidates, max_order, active_topics = self.chain.sample_next_distribution(
            tokens,
            temperature=self.temp,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.rep_penalty,
            topic_cache_weight=self.topic_cache,
        )
        preview = self.chain.tokenizer.decode(tokens[-8:]).strip()
        print(f"Context tail: \"{preview}\" (matched suffix depth L={max_order})")
        for c in candidates[:10]:
            tok_disp = repr(str(c["token"]).replace(self.chain.tokenizer.WORD_PREFIX, " "))
            prob_pct = float(c["prob"]) * 100.0
            status = "kept" if c["kept"] else "pruned"
            print(f"  {tok_disp:<16} {prob_pct:6.2f}%  [{status}]")
        if active_topics:
            topic_str = ", ".join(
                f"{t.lstrip(self.chain.tokenizer.WORD_PREFIX)} ({w:.2f})"
                for t, w in active_topics
            )
            print(f"Active topics: {topic_str}")

    def handle_command(self, raw_line: str) -> bool:
        """
        Executes a `/command`. Returns False if the user requested to quit,
        True otherwise.
        """
        parts = raw_line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        try:
            if cmd in ("/quit", "/exit", "/q"):
                return False

            elif cmd in ("/help", "/?"):
                self.print_help()

            elif cmd in ("/params", "/status", "/info"):
                self.print_params()

            elif cmd in ("/temp", "/temperature"):
                if not arg:
                    print(f"temp = {self.temp:.2f}")
                else:
                    val = float(arg)
                    if val <= 0.0:
                        raise ValueError("Temperature must be > 0 (e.g. 0.1 to 2.0).")
                    self.temp = val
                    print(f"temp set to {self.temp:.2f}")

            elif cmd in ("/topk", "/top-k"):
                if not arg:
                    print(f"top-k = {self.top_k}")
                else:
                    val = int(arg)
                    if val < 0:
                        raise ValueError("Top-K must be >= 0 (0 disables Top-K).")
                    self.top_k = val
                    print(f"top-k set to {self.top_k}")

            elif cmd in ("/topp", "/top-p"):
                if not arg:
                    print(f"top-p = {self.top_p:.2f}")
                else:
                    val = float(arg)
                    if not (0.0 < val <= 1.0):
                        raise ValueError("Top-P must be in (0.0, 1.0].")
                    self.top_p = val
                    print(f"top-p set to {self.top_p:.2f}")

            elif cmd in ("/rep", "/rep-penalty", "/penalty"):
                if not arg:
                    print(f"rep-penalty = {self.rep_penalty:.2f}")
                else:
                    val = float(arg)
                    if val < 1.0:
                        raise ValueError("Repetition penalty must be >= 1.0.")
                    self.rep_penalty = val
                    print(f"rep-penalty set to {self.rep_penalty:.2f}")

            elif cmd in ("/tokens", "/length", "/len"):
                if not arg:
                    print(f"tokens = {self.max_tokens}")
                else:
                    val = int(arg)
                    if val < 1:
                        raise ValueError("Max tokens must be >= 1.")
                    self.max_tokens = val
                    print(f"tokens set to {self.max_tokens}")

            elif cmd in ("/window", "/context"):
                if not arg:
                    print(f"window = {self.chain.context_window}")
                else:
                    val = int(arg)
                    if not (1 <= val <= 512):
                        raise ValueError("Context window must be between 1 and 512.")
                    self.chain.context_window = val
                    print(f"window set to {self.chain.context_window} tokens")

            elif cmd in ("/suffix", "/max-suffix"):
                if not arg:
                    print(f"max-suffix = {self.chain.max_suffix_order}")
                else:
                    val = int(arg)
                    if not (2 <= val <= 16):
                        raise ValueError("Max suffix lock must be between 2 and 16.")
                    self.chain.max_suffix_order = val
                    print(f"max-suffix set to {self.chain.max_suffix_order}")

            elif cmd in ("/topic", "/topic-cache"):
                if not arg:
                    print(f"topic-cache = {self.topic_cache:.2f}")
                else:
                    val = float(arg)
                    if val < 0.0:
                        raise ValueError("Topic cache weight must be >= 0.0.")
                    self.topic_cache = val
                    print(f"topic-cache set to {self.topic_cache:.2f}")

            elif cmd == "/delay":
                if not arg:
                    print(f"delay = {self.delay_ms} ms/tok")
                else:
                    val = int(arg)
                    if val < 0:
                        raise ValueError("Delay must be >= 0 ms.")
                    self.delay_ms = val
                    print(f"delay set to {self.delay_ms} ms/tok")

            elif cmd == "/subwords":
                self.show_subwords = not self.show_subwords
                print(f"subwords display: {'on' if self.show_subwords else 'off'}")

            elif cmd == "/topics":
                if not self.last_topics:
                    print("No active topics recorded yet. Generate a passage first.")
                else:
                    formatted = ", ".join(
                        f"{t.lstrip(self.chain.tokenizer.WORD_PREFIX)} ({w:.2f})"
                        for t, w in self.last_topics
                    )
                    print(f"512-tok active topics: {formatted}")

            elif cmd == "/inspect":
                self.inspect_seed(arg)

            elif cmd == "/load":
                if not arg:
                    raise ValueError("Usage: /load <path/to/model.json>")
                self.chain.load_model_file(arg)
                self.model_path = arg
                print(
                    f"Loaded '{arg}' ({len(self.chain.suffix_array)} suffix states, "
                    f"window={self.chain.context_window})"
                )

            elif cmd == "/save":
                target = arg or self.model_path
                self.chain.save_model_file(target)
                print(f"Saved model to '{target}'")

            else:
                print(f"Unknown command '{cmd}'. Type /help for available commands.")

        except Exception as exc:
            print(f"[error] {exc}")

        return True

    def run_repl(self) -> None:
        """Runs the interactive `>>> ` prompt loop."""
        vocab_size = max(0, len(self.chain.tokenizer.vocab) - 1)
        suffix_count = len(self.chain.suffix_array)
        print(
            f"Subword Markov CLI | {self.model_path} "
            f"({vocab_size} BPE tokens, {suffix_count} suffix states, "
            f"{self.chain.context_window}-tok window)"
        )
        print(
            f"temp={self.temp:.2f} | top-k={self.top_k} | top-p={self.top_p:.2f} | "
            f"rep={self.rep_penalty:.2f} | delay={self.delay_ms}ms | type /help for commands"
        )

        while True:
            try:
                user_input = input(">>> ")
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue

            stripped = user_input.strip()
            if stripped.startswith("/"):
                if not self.handle_command(stripped):
                    break
            else:
                self.generate(stripped)


# ==============================================================================
# 4. COMMAND-LINE ARGUMENT PARSING & ENTRYPOINT
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an exported Subword Markov model.json from the terminal."
    )
    parser.add_argument(
        "-m",
        "--model",
        default="model.json",
        help="Path to model.json exported from the web app (default: model.json)",
    )
    parser.add_argument(
        "--temp",
        "--temperature",
        dest="temp",
        type=float,
        default=0.85,
        help="Sampling temperature (default: 0.85)",
    )
    parser.add_argument(
        "--top-k",
        "--topk",
        dest="top_k",
        type=int,
        default=20,
        help="Top-K cutoff; 0 disables Top-K (default: 20)",
    )
    parser.add_argument(
        "--top-p",
        "--topp",
        dest="top_p",
        type=float,
        default=0.90,
        help="Top-P nucleus probability threshold (default: 0.90)",
    )
    parser.add_argument(
        "--rep-penalty",
        "--repetition-penalty",
        dest="rep_penalty",
        type=float,
        default=1.15,
        help="Repetition penalty across recent 36 tokens (default: 1.15)",
    )
    parser.add_argument(
        "-n",
        "--tokens",
        "--max-tokens",
        dest="tokens",
        type=int,
        default=160,
        help="Maximum subtokens to generate per passage (default: 160)",
    )
    parser.add_argument(
        "--window",
        "--context",
        dest="window",
        type=int,
        default=None,
        help="Override context window size up to 512 tokens",
    )
    parser.add_argument(
        "--max-suffix",
        dest="max_suffix",
        type=int,
        default=None,
        help="Override max suffix match depth (2..16)",
    )
    parser.add_argument(
        "--topic-cache",
        dest="topic_cache",
        type=float,
        default=0.65,
        help="Weight for 512-token IDF & PMI topic cache (default: 0.65)",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=10,
        help="Delay in milliseconds between streamed tokens; 0 = instant (default: 10)",
    )
    parser.add_argument(
        "--subwords",
        action="store_true",
        help="Display '|' markers between BPE subword tokens",
    )
    parser.add_argument(
        "--seed",
        default="",
        help="Initial seed prompt text",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Generate a single passage (using --seed or random start) and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chain = SubwordMarkovChain(context_window=512, max_suffix_order=4)

    try:
        if os.path.exists(args.model):
            chain.load_model_file(args.model)
        else:
            raise FileNotFoundError(
                f"Model file '{args.model}' not found. Place 'model.json' in the "
                f"current directory or specify --model <file.json>."
            )
    except Exception as exc:
        print(f"[error] Failed to initialize model: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.window is not None:
        chain.context_window = min(512, max(1, args.window))
    if args.max_suffix is not None:
        chain.max_suffix_order = min(16, max(2, args.max_suffix))

    cli = MarkovCLI(chain, args)

    if args.once:
        cli.generate(args.seed)
        return

    if args.seed:
        print(f">>> {args.seed}")
        cli.generate(args.seed)

    cli.run_repl()


if __name__ == "__main__":
    main()
