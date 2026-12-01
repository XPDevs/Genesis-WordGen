"""Portable single-file model bundles.

A ``.gwm`` file is a plain ZIP archive holding everything one model needs to
run: the word inventory, the knowledge records, the dialogue vocabulary, the
token vocabulary and the counted (context -> token) cells.  Nothing in it
depends on ``data/`` or ``.wordgen-cache/``, so one file can be copied between
copies of the project.

The file contains counts and vocabulary, never sentences.  Opening it rebuilds
an :class:`wordgen.engine.Engine` with the bundled data and the bundled
statistics, without recounting anything.

Layout::

    manifest.json           format, version, scale, source file sizes
    tokens.json             the model's token vocabulary
    unigram.json            counted occurrence totals per token id
    counts/keys.bin         uint64 (context hash << 20 | token id), sorted
    counts/values.bin       uint32 counts, parallel to keys
    counts/ctx_keys.bin     uint64 distinct context hashes, sorted
    counts/ctx_totals.bin   uint32 total count per context
    counts/ctx_types.bin    uint32 distinct continuations per context
    data/words.txt          the word inventory used by the model
    data/knowledge.jsonl    the concept records used by the model
    data/dialogue.jsonl     the dialogue vocabulary used by the model
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .engine import Engine
from .knowledge import KnowledgeBase
from .lexicon import Lexicon
from .predictor import TokenPredictor

FORMAT = "genesis-gwm-1"
SUFFIX = ".gwm"
_ARRAYS = ("keys", "values", "ctx_keys", "ctx_totals", "ctx_types")
_DATA_FILES = (("words", "words.txt"), ("knowledge", "knowledge.jsonl"), ("dialogue", "dialogue.jsonl"))


class ModelFileError(ValueError):
    """Raised when a model bundle is missing, damaged or of an unknown format."""


def write_model(
    destination: str | Path,
    *,
    predictor: TokenPredictor,
    words_path: str | Path,
    knowledge_path: str | Path,
    dialogue_path: str | Path,
    manifest_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a complete portable model and return its manifest."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = predictor.to_payload()
    store = state["store"]
    counts = {
        name: {
            "typecode": store[name].typecode,
            "itemsize": store[name].itemsize,
            "length": len(store[name]),
        }
        for name in _ARRAYS
    }
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "engine": __version__,
        "order": state["order"],
        "discount": state["discount"],
        "tokens": state["tokens_counted"],
        "sentences": state["sentences"],
        "cells": store["cells"],
        "contexts": store["contexts"],
        "vocabulary": len(state["tokens"]),
        "files": {key: f"data/{name}" for key, name in _DATA_FILES},
        "counts": counts,
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        archive.writestr("tokens.json", json.dumps(state["tokens"]))
        archive.writestr("unigram.json", json.dumps(state["unigram"]))
        for key, name in _DATA_FILES:
            source = {"words": words_path, "knowledge": knowledge_path, "dialogue": dialogue_path}[key]
            archive.writestr(f"data/{name}", Path(source).read_bytes())
        for name in _ARRAYS:
            archive.writestr(f"counts/{name}.bin", store[name].tobytes())
        archive.writestr(
            "README.txt",
            "Genesis-SPT-7.0 portable model file.\n"
            "Run it with: ./chat.sh   and choose this file, or\n"
            "             python3 main.py --model <this file>\n"
            "It carries its own word list, knowledge records, vocabulary and counted\n"
            "next-token cells. It needs a copy of the Genesis-WordGen code to execute.\n"
            "This file stores integer counts, not sentences and not neural weights.\n",
        )
    temporary.replace(destination)
    manifest["size_bytes"] = destination.stat().st_size
    return manifest


def read_manifest(path: str | Path) -> dict[str, Any]:
    """Read only a bundle's manifest, for menus and reports."""
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
    except (OSError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise ModelFileError(f"not a readable model file: {path} ({exc})") from exc
    if manifest.get("format") != FORMAT:
        raise ModelFileError(f"unsupported model format in {path}: {manifest.get('format')!r}")
    return manifest


def load_engine(path: str | Path) -> tuple[Engine, dict[str, Any], tempfile.TemporaryDirectory]:
    """Load a bundle into an Engine backed entirely by the file's own data.

    The returned temporary-directory handle owns the extracted data files; keep
    it alive for as long as the engine is used.
    """
    path = Path(path)
    manifest = read_manifest(path)
    holder = tempfile.TemporaryDirectory(prefix="genesis-model-")
    root = Path(holder.name)
    try:
        with zipfile.ZipFile(path) as archive:
            for name in ("words.txt", "knowledge.jsonl", "dialogue.jsonl"):
                (root / name).write_bytes(archive.read(f"data/{name}"))
            tokens = json.loads(archive.read("tokens.json"))
            unigram = json.loads(archive.read("unigram.json"))
            store: dict[str, Any] = {}
            for name in _ARRAYS:
                meta = manifest["counts"][name]
                values = array(meta["typecode"])
                values.frombytes(archive.read(f"counts/{name}.bin"))
                if len(values) != int(meta["length"]):
                    raise ModelFileError(f"damaged counts array: {name}")
                store[name] = values
        store["cells"] = int(manifest["cells"])
        store["contexts"] = int(manifest["contexts"])
        predictor = TokenPredictor(order=int(manifest["order"]),
                                   discount=float(manifest.get("discount", 0.9)))
        if not predictor.load_payload({
            "format": TokenPredictor.FORMAT,
            "order": int(manifest["order"]),
            "discount": float(manifest.get("discount", 0.9)),
            "tokens": tokens,
            "tokens_counted": int(manifest["tokens"]),
            "sentences": int(manifest["sentences"]),
            "unigram": unigram,
            "store": store,
        }):
            raise ModelFileError("bundle statistics could not be loaded")
        lexicon = Lexicon(root / "words.txt")
        knowledge = KnowledgeBase(root / "knowledge.jsonl", root / "dialogue.jsonl")
        engine = Engine(lexicon=lexicon, knowledge=knowledge, predictor=predictor)
        engine.model_path = str(path)
        engine.model_manifest = manifest
        engine.model_holder = holder
        return engine, manifest, holder
    except Exception:
        holder.cleanup()
        raise
