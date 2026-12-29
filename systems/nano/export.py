"""Export a native PocketRoute IQ2_XXS archive into a text GGUF.

The pinned llama.cpp converter handles metadata, non-experts and the Tekken
vocabulary. The routed projections are already quantized by fit.cu. They are
copied byte for byte. Passing --native-mx keeps all routed MXFP4 codes.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pack import FORM, K, coverage, describe, dimensions, name
from source import MANIFEST, digest, require, verify

PIN = {
    "models/templates/mistralai-NemoChonk.jinja": "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986",
    "conversion/nemochonk.py": "2a9e068b8df2544024b9c5ce2ce4f20c02a89055fbcb0b349c79511cbe23e395",
    "conversion/base.py": "b9dee593bc3619be912d82748b27290ee8d38d0e7c6f6c42c11f6e2c2544ad75",
}
PAT = re.compile(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight")


def check_archive(archive, layout):
    m = json.loads((archive / "manifest.json").read_text(encoding="ascii"))
    require(m["format"] == FORM and m["source"] == MANIFEST["revision"], "archive identity")
    require(
        0 <= m["rounds"] <= 16 and 0 <= m["blend"] <= 1 and 0 <= m["refinements"] <= 16,
        "invalid archive parameters",
    )

    def inspect(key):
        sublayer, block, proj = key
        item = describe(archive, block, proj, m["rounds"], m["blend"], m["refinements"])
        require(item["sublayer"] == sublayer, "sublayer mismatch")
        return (block, proj), item

    jobs = [(s, b, proj) for s, b in layout.items() for proj in K]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rec = dict(pool.map(inspect, jobs))
    require(len(rec) == 56 and list(rec.values()) == m["records"], "wrong expert coverage")
    return rec


def routed_key(tensor):
    match = PAT.fullmatch(tensor)
    if match is None:
        raise ValueError("unexpected expert tensor " + tensor)
    return int(match[1]), "w1" if match[2] == "up" else "w2"


def export(o):
    if o.output.exists() or o.output.suffix != ".gguf" or not 1 <= o.threads <= 64:
        raise ValueError("choose new GGUF path and a valid thread count")
    verify(o.snapshot)
    print("verified snapshot", MANIFEST["revision"], flush=True)
    layout, _ = coverage(o.snapshot)
    rec = check_archive(o.archive, layout) if o.archive else {}
    print("verified expert projections", len(rec), flush=True)
    root = o.llama.resolve()
    for k, v in PIN.items():
        require(digest(root / k) == v, "use the pinned upstream tree")
    sys.path[:0] = [str(root / "gguf-py"), str(root)]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    import gguf
    import torch
    from conversion.nemochonk import NemoChonkModel

    torch.set_num_threads(o.threads)
    mx = gguf.GGMLQuantizationType.MXFP4
    iq = gguf.GGMLQuantizationType.IQ2_XXS
    seen = set()

    class Text(NemoChonkModel):
        model_arch = NemoChonkModel.model_arch
        no_mtp = True

        def prepare_tensors(self):
            add = self.gguf_writer.add_tensor

            def insert(key, tensor, *args, **kwargs):
                if kwargs.get("raw_dtype") == mx:
                    block, proj = routed_key(key)
                    require((block, proj) not in seen, "duplicate expert tensor")
                    seen.add((block, proj))
                    if o.archive:
                        require((block, proj) in rec, "missing fitted matrix")
                        path = o.archive / (name(block, proj) + ".iq2")
                        tensor = np.memmap(path, dtype=np.uint8, mode="r", shape=dimensions(proj))
                        kwargs["raw_dtype"] = iq
                return add(key, tensor, *args, **kwargs)

            self.gguf_writer.add_tensor = insert
            try:
                super().prepare_tensors()
            finally:
                self.gguf_writer.add_tensor = add
            require(seen == {(b, p) for b in layout.values() for p in K}, "wrong block layout")
            self.ftype = (
                gguf.LlamaFileType.MOSTLY_IQ2_XXS
                if o.archive
                else gguf.LlamaFileType.MOSTLY_MXFP4_MOE
            )

    o.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = o.output.with_name(o.output.stem + ".building.gguf")
    require(not tmp.exists(), "partial export exists")
    with torch.inference_mode(), tempfile.TemporaryDirectory() as td:
        # Only the pinned snapshot and a known chat template can influence conversion.
        view = Path(td) / "NemoChonk-Nano-95B-A7B-Preview"
        view.mkdir()
        for filename in MANIFEST["files"]:
            (view / filename).symlink_to((o.snapshot / filename).resolve())
        (view / "chat_template.jinja").symlink_to(
            root / "models/templates/mistralai-NemoChonk.jinja"
        )
        model = Text(
            view,
            gguf.LlamaFileType.MOSTLY_Q8_0,
            tmp,
            model_name="PocketRoute Mistral 5 Nano Preview",
        )
        model.write()
    reader = gguf.GGUFReader(tmp)
    require(
        reader.fields["general.architecture"].contents() == "nemochonk"
        and reader.fields["nemochonk.block_count"].contents() == 40
        and reader.fields["nemochonk.expert_count"].contents() == 512
        and reader.fields["nemochonk.expert_used_count"].contents() == 10
        and reader.fields["tokenizer.chat_template"].contents(),
        "invalid metadata",
    )
    actual = {}
    import hashlib

    for t in reader.tensors:
        if not PAT.fullmatch(t.name):
            continue
        key = routed_key(t.name)
        rows, cols = K[key[1]]
        require(
            tuple(t.shape[:3]) == (cols, rows, 512)
            and t.tensor_type == (iq if o.archive else mx)
            and key not in actual,
            "incorrect projection encoding",
        )
        if o.archive:
            require(hashlib.sha256(t.data).hexdigest() == rec[key]["sha256"], "changed IQ2 bytes")
        actual[key] = int(t.n_bytes)
    require(set(actual) == seen, "exported expert set changed")
    print("checked", len(actual), "matrices", sum(actual.values()), "bytes", flush=True)
    sha = digest(tmp)
    os.link(tmp, o.output)
    tmp.unlink()
    print("exported", o.output.stat().st_size, sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--llama", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--archive", type=Path)
    g.add_argument("--native-mx", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    os.umask(0o077)
    export(p.parse_args())
