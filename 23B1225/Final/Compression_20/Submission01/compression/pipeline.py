"""The compression pipeline: one flow, identical for every technique.

    flow():
      1  _validate_config()    CompressConfig + technique config; no model loaded yet
      2  _load()               bf16 load, fp32 tensors restored from the base files
      3  _prepare()            vision guard and hashes; tie-dedup -> aliases; eligible names
      4  _apply_technique()    registry lookup -> Technique.run -> EncodedModel
      4b _entropy_code()       (entropy_code on: Track 1) rANS on the integer codes,
                               lossless, checked against the decompression decoder
      5  _assemble()           technique entries + vision entries
      6  _validate()           coverage, vision, dtypes, codecs, decode, error
      6b _head_penalty()       (head_penalty_path set) fit u on the DECODED live model;
                               stored as one small tensor + a metadata block that
                               the restorer turns into an untied, penalised head
      7  _size_check()         graders' rule; raises before anything is written
      8  _save()               weights, metadata, config and tokenizer assets
      9  _post_save_checks()   re-measure from disk, directory contents

The technique decides how each eligible tensor is encoded. Everything else -
loading, the vision tower, validation, measurement, saving - lives here and
does not change when the technique does.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .codecs import RANS_OF, raw
from .pipeline_helpers import artifact, head_penalty, loading, validation
from .pipeline_helpers import vision as vision_helper
from .techniques import TECHNIQUES
from .utils import size_check
from .utils.config import CompressConfig
from .utils.contracts import EncodedEntry, EncodedModel


@dataclass
class Loaded:
    model: torch.nn.Module
    model_cfg: object
    class_name: str
    source: str
    reference: object   # loading.ReferenceWeights


@dataclass
class Prepared:
    vision_names: list[str]
    vision_snapshot: dict[str, str]
    eligible: tuple[str, ...]
    aliases: dict[str, str]


class Pipeline:
    def __init__(self, config: CompressConfig):
        self.config = config
        self.out = Path(config.output_path)

    # ------------------------------------------------------------------ flow
    def flow(self) -> dict:
        c = self.config
        print(f"[pipeline] technique {c.technique}  target {c.target_pct}%  "
              f"margin {c.size_margin_pct}  device {c.device}")

        tech_config, fallback_config = self._validate_config()
        hp_config = self._head_penalty_config()
        loaded = self._load()
        prep = self._prepare(loaded)

        fallback_used = False
        try:
            encoded = self._apply_technique(c.technique, tech_config, loaded, prep)
        except Exception as exc:
            if not c.allow_fallback:
                raise
            print(f"[pipeline] !! technique '{c.technique}' FAILED: {type(exc).__name__}: {exc}")
            print(f"[pipeline] !! allow_fallback: reloading, then '{c.fallback_technique}'")
            # The failed technique may have mutated the model (GPTQ writes
            # dequantised weights back), so the fallback needs a fresh load.
            del loaded, prep
            gc.collect()
            loaded = self._load()
            prep = self._prepare(loaded)
            encoded = self._apply_technique(c.fallback_technique, fallback_config, loaded, prep)
            fallback_used = True

        if c.entropy_code:
            encoded = self._entropy_code(encoded)
        entries, tensors = self._assemble(loaded, prep, encoded)
        report = self._validate(loaded, prep, encoded, entries, tensors)
        hp_meta = None
        if hp_config is not None:
            hp_tensors, hp_meta = self._head_penalty(hp_config, loaded, entries)
            tensors.update(hp_tensors)
        size = self._size_check(tensors)
        metadata = self._metadata(loaded, prep, encoded, fallback_used, entries, size, report)
        if hp_meta is not None:
            metadata["head_penalty"] = hp_meta
        self._save(loaded, tensors, metadata)

        del tensors, entries, encoded, loaded, prep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self._post_save_checks(size)

    # ------------------------------------------------------------------ steps
    def _validate_config(self):
        c = self.config
        c.validate(TECHNIQUES)
        tech_config = TECHNIQUES[c.technique].config_cls.from_json(c.technique_config_path)
        tech_config.validate()
        fallback_config = None
        if c.allow_fallback:
            fb_cls = TECHNIQUES[c.fallback_technique].config_cls
            fallback_config = fb_cls.from_json(c.fallback_config_path)
            fallback_config.validate()
        print(f"[pipeline] configs valid: {type(tech_config).__name__}")
        return tech_config, fallback_config

    def _head_penalty_config(self):
        if not self.config.head_penalty_path:
            return None
        cfg = head_penalty.HeadPenaltyConfig.from_json(self.config.head_penalty_path)
        cfg.validate()
        print(f"[pipeline] head penalty: {len(cfg.tokens)} tokens "
              f"{sorted(set(cfg.tokens.values()))}")
        return cfg

    def _head_penalty_sequences(self, cfg, loaded: Loaded):
        """Tokenised calibration traces for the fit (a test hook overrides this)."""
        from transformers import AutoTokenizer

        from .techniques.gptqv2.calibration import load_traces, resolve_calibration

        tok = AutoTokenizer.from_pretrained(loading.source_dir(loaded.source))
        texts = load_traces(resolve_calibration(cfg.calibration))
        return head_penalty.sequences(tok, texts, cfg.n_seqs, cfg.seq_len, cfg.seed)

    def _head_penalty(self, cfg, loaded: Loaded, entries):
        t0 = time.time()
        seqs = self._head_penalty_sequences(cfg, loaded)
        tensors, meta = head_penalty.build(loaded.model, entries, cfg, seqs, self.config.device)
        meta["minutes"] = round((time.time() - t0) / 60, 2)
        return tensors, meta

    def _load(self) -> Loaded:
        c = self.config
        source = loading.resolve_source(c.model_name, c.checkpoint_path)
        print(f"[pipeline] source {source}")
        cfg = loading.load_config(source)
        model, class_name = loading.load_model(source, cfg)
        reference = loading.ReferenceWeights(loading.source_dir(source))
        loading.restore_source_dtypes(model, reference)
        return Loaded(model, cfg, class_name, source, reference)

    def _prepare(self, loaded: Loaded) -> Prepared:
        """Guard and hash the vision tower, then split the rest into eligible
        names and aliases. The first name per storage pointer is eligible;
        later names become aliases, or tied embeddings get encoded - and
        counted - twice."""
        sd = loaded.model.state_dict()
        split = vision_helper.classify(sd)
        vision_helper.guard(loaded.model_cfg, split, loading.is_multimodal)
        vision_names = split["vision_names"]
        vision_set = set(vision_names)

        first: dict[int, str] = {}
        eligible: list[str] = []
        aliases: dict[str, str] = {}
        for name, t in sd.items():
            ptr = t.untyped_storage().data_ptr()
            if ptr in first:
                aliases[name] = first[ptr]
                continue
            first[ptr] = name
            if name not in vision_set:
                eligible.append(name)
        print(f"[pipeline] eligible {len(eligible)}  aliases {len(aliases)}  "
              f"vision {len(vision_names)}")
        return Prepared(vision_names, vision_helper.snapshot(sd, vision_names),
                        tuple(eligible), aliases)

    def _apply_technique(self, name: str, tech_config, loaded: Loaded, prep: Prepared):
        technique = TECHNIQUES[name]()
        return technique.run(loaded.model, prep.eligible, tech_config, self.config.device)

    def _entropy_code(self, encoded: EncodedModel) -> EncodedModel:
        """Track 1: rANS-code the integer codes of every affine_int* entry
        (codecs/rans.py). Lossless, and checked here rather than assumed: the
        DECOMPRESSION decoder must rebuild exactly the packed bytes the
        technique produced, or the run stops before anything is validated or
        written. Everything the technique chose - codes, scales, zero points,
        pre-scales, kept rows - is unchanged."""
        from decompression.codecs import rans as rans_dec

        t0 = time.time()
        entries: dict[str, EncodedEntry] = {}
        by_label: dict[str, dict] = {}
        for name, e in encoded.entries.items():
            wrapper = RANS_OF.get(e.codec)
            if wrapper is None:
                entries[name] = e
                continue
            t, p = wrapper.wrap(e.tensors, e.params)
            coded = sum(t[f].numel() * t[f].element_size()
                        for f in ("rans_words", "rans_states", "rans_freq"))
            s = by_label.setdefault(f"int{e.params['bits']}", {"tensors": 0, "kept_packed": 0,
                                                             "codes": 0, "packed_bytes": 0,
                                                             "coded_bytes": 0})
            if coded >= e.tensors["qweight"].numel():
                # A tiny tensor: the per-lane states and the table cost more
                # than the entropy saves. Keep the packed codes.
                entries[name] = e
                s["kept_packed"] += 1
                continue
            if not torch.equal(rans_dec.unpack_qweight(t, p), e.tensors["qweight"]):
                raise RuntimeError(f"entropy coding of {name} is not lossless - coder bug")
            entries[name] = EncodedEntry(wrapper.NAME, t, p, e.produced_by)
            s["tensors"] += 1
            s["codes"] += int(p["rans_n"])
            s["packed_bytes"] += e.tensors["qweight"].numel()
            s["coded_bytes"] += coded
        for s in by_label.values():
            s["bits_per_code"] = round(8 * s["coded_bytes"] / max(s["codes"], 1), 4)
        saved = sum(s["packed_bytes"] - s["coded_bytes"] for s in by_label.values())
        summary = {"by_label": by_label, "bytes_saved": saved,
                   "minutes": round((time.time() - t0) / 60, 2)}
        print(f"[pipeline] entropy coding: {saved / 2 ** 20:.1f} MiB saved in "
              f"{summary['minutes']} min; " + ", ".join(
                  f"{k} {v['bits_per_code']} b/code over {v['tensors']} tensors"
                  for k, v in sorted(by_label.items())))
        return EncodedModel(entries=entries, technique=encoded.technique,
                            technique_config=encoded.technique_config,
                            diagnostics={**encoded.diagnostics, "entropy_coding": summary})

    def _assemble(self, loaded: Loaded, prep: Prepared, encoded):
        entries: dict[str, EncodedEntry] = dict(encoded.entries)
        sd = loaded.model.state_dict()
        for n in prep.vision_names:
            t, p = raw.encode(sd[n], torch.bfloat16)
            entries[n] = EncodedEntry(codec=raw.NAME, tensors=t, params=p,
                                      produced_by="pipeline")
        tensors = {f"{n}::{f}": v for n, e in entries.items() for f, v in e.tensors.items()}
        return entries, tensors

    def _validate(self, loaded: Loaded, prep: Prepared, encoded, entries, tensors) -> dict:
        return validation.validate(
            encoded=encoded, eligible=prep.eligible, aliases=prep.aliases,
            vision_names=prep.vision_names, state_dict_after=loaded.model.state_dict(),
            vision_snapshot=prep.vision_snapshot, entries=entries, tensors=tensors,
            reference=loaded.reference, error_ceilings=self.config.error_ceilings)

    def _size_check(self, tensors) -> dict:
        size = size_check.measure_tensors(tensors)
        print(f"[size] text {size['text_bytes']:,} bytes  vision {size['vision_bytes']:,} bytes  "
              f"size_frac {100 * size['size_frac']:.3f}%  "
              f"(graders' denominator {size_check.ORIGINAL_TEXT_GIB} GiB)")
        if self.config.target_pct is not None:
            size_check.assert_under(size["size_frac"], self.config.target_pct,
                                    self.config.size_margin_pct)
        return size

    def _metadata(self, loaded: Loaded, prep: Prepared, encoded, fallback_used,
                  entries, size, report) -> dict:
        return {
            "format": artifact.FORMAT,
            "model_name": self.config.model_name,
            "model_class": loaded.class_name,
            "technique": {"name": encoded.technique, "config": encoded.technique_config},
            "fallback_used": fallback_used,
            "entries": {n: {"codec": e.codec, "params": e.params, "produced_by": e.produced_by}
                        for n, e in entries.items()},
            "aliases": prep.aliases,
            "size": {**size, "denominator_gib": size_check.ORIGINAL_TEXT_GIB},
            "validation": report,
            "diagnostics": encoded.diagnostics,
        }

    def _save(self, loaded: Loaded, tensors, metadata) -> None:
        artifact.save(self.out, tensors, metadata)
        self._copy_assets(loaded)
        print(f"[pipeline] saved to {self.out}")

    def _copy_assets(self, loaded: Loaded) -> None:
        artifact.copy_assets(loaded.source, self.out, loaded.model)

    def _post_save_checks(self, size_before: dict) -> dict:
        from safetensors import safe_open

        from decompression.codecs import DECODERS

        problems = []
        on_disk = size_check.measure_dir(self.out)
        if on_disk["files"] != [artifact.WEIGHTS]:
            problems.append(f"expected exactly one weights file, found {on_disk['files']}")
        if on_disk["text_bytes"] != size_before["text_bytes"]:
            problems.append(f"on-disk text bytes {on_disk['text_bytes']:,} != "
                            f"pre-save {size_before['text_bytes']:,}")
        for req in ("config.json", "tokenizer_config.json", artifact.META):
            if not (self.out / req).exists():
                problems.append(f"missing {req}")
        if not artifact.has_chat_template(self.out):
            problems.append("no chat template in the checkpoint")

        meta = artifact.load_metadata(self.out)
        if meta.get("format") != artifact.FORMAT:
            problems.append(f"metadata format {meta.get('format')!r}")
        with safe_open(str(self.out / artifact.WEIGHTS), framework="pt", device="cpu") as h:
            keys = set(h.keys())
        for n, e in meta["entries"].items():
            missing = [f for f in DECODERS[e["codec"]].FIELDS if f"{n}::{f}" not in keys]
            if missing:
                problems.append(f"metadata entry {n} has no stored {missing}")

        if problems:
            raise RuntimeError("post-save checks failed:\n  - " + "\n  - ".join(problems))
        print(f"[pipeline] post-save OK: size_frac {100 * on_disk['size_frac']:.3f}% "
              f"measured from disk with the graders' rule")
        return on_disk
