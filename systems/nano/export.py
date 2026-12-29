"""Export a native PocketRoute IQ2_XXS archive into a text GGUF.

The pinned llama.cpp converter handles metadata, non-experts and the Tekken
vocabulary. The routed projections are already quantized by fit.cu. They are
copied byte for byte. Passing --native-mx keeps all routed MXFP4 codes.
Optionally fit the same W4 weights used by the native small-batch graph.
"""

import argparse
import hashlib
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
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if o.w4_library is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import gguf
    import torch
    from conversion.nemochonk import NemoChonkModel

    torch.set_num_threads(o.threads)
    mx = gguf.GGMLQuantizationType.MXFP4
    iq = gguf.GGMLQuantizationType.IQ2_XXS
    seen = set()
    dense = {}
    if o.w4_library:
        from conversion.base import LazyTorchTensor
        from dense_gguf import convert
        from dense_study import eligible
        from native import Device

        torch.cuda.set_device(o.device)
        device = Device(o.w4_library, o.device, dense_bits=4)
        print("W4 dense mode", o.device, flush=True)

    class Text(NemoChonkModel):
        model_arch = NemoChonkModel.model_arch
        no_mtp = True

        def modify_tensors(self, data_torch, name, bid):
            for key, tensor in super().modify_tensors(data_torch, name, bid):
                if o.w4_library and eligible(name):
                    matrix = LazyTorchTensor.to_eager(tensor)
                    require(key not in dense and matrix.ndim == 2, "unexpected matrix")
                    codes = convert(matrix, device, gguf)
                    dense[key] = (tuple(reversed(matrix.shape)), hashlib.sha256(codes).hexdigest())
                    self.gguf_writer.add_tensor(
                        key, codes, raw_dtype=gguf.GGMLQuantizationType.Q4_0
                    )
                    if len(dense) % 25 == 0:
                        print("W4 projections", len(dense), flush=True)
                else:
                    yield key, tensor

        def tensor_force_quant(self, name, new_name, bid, n_dims):
            if o.w4_library:
                return (
                    gguf.GGMLQuantizationType.BF16
                    if name == "tok_embeddings.weight"
                    else gguf.GGMLQuantizationType.F32
                )
            return super().tensor_force_quant(name, new_name, bid, n_dims)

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

    dense_read = 0
    n_params = 0
    for t in reader.tensors:
        if t.name in dense:
            shape, h = dense[t.name]
            require(
                t.tensor_type == gguf.GGMLQuantizationType.Q4_0
                and tuple(t.shape) == shape
                and hashlib.sha256(t.data).hexdigest() == h,
                "changed W4 projection",
            )
            dense_read += 1
            n_params += int(np.prod(shape))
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
    if o.w4_library:
        require(
            dense_read == len(dense) == 329 and n_params == 4136632320,
            "wrong dense tensor coverage",
        )
        require(
            any(
                t.name == "token_embd.weight" and t.tensor_type == gguf.GGMLQuantizationType.BF16
                for t in reader.tensors
            ),
            "expected BF16 input lookup",
        )
        print("checked W4", dense_read, n_params, flush=True)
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
    p.add_argument(
        "--w4-library", type=Path, help="native CUDA library for matching Q4_0 dense projections"
    )
    p.add_argument("--device", type=int, default=0)
    os.umask(0o077)
    export(p.parse_args())
