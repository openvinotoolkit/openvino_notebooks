# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""IR-level surgery on the exported FasterWAM units: the VAE encoder's dead depth taps.

Pure OpenVINO-graph / IR-XML surgery: no torch, no checkpoint, no export.  This is what
`export_units.py --step surgery` runs between the ONNX->IR conversion and the INT8 step, and it is
also a CLI of its own -- `python ir_surgery.py <IR xml> [--keep-fp16-archive]`.  It is idempotent: a
second run recognises the already-folded graph, says so and writes nothing.

VAE depth-tap fold
------------------
Every `Conv3D` with `kernel[0] == 3` in the VAE encoder sits behind a `Pad` on a `D == 1` tensor that
puts the single frame at depth index p (p == 2 for this export), so the Pad's two *other* depth taps
multiply exact zeros: `Conv3D(kd=3, W[:, :, p])` == `Conv3D(kd=1, W[:, :, p:p+1])`, with the Pad's
spatial pads absorbed into the convolution and the Pad dropped as unreachable.  The weight slice is
exact (same dtype, no re-quantisation).  OpenVINO stores `Pad`'s pads_begin/pads_end as *runtime*
int64 inputs computed from a constant sub-graph, so the fold reads the literal values with a small
numpy evaluator instead of guessing them.

The exported VAE is the 4-D encoder by default (`--vae-4d`), which has no depth taps left to fold:
`export_units.py --step surgery` reports the skip instead of running this, and `--no-vae-4d` is what
makes it worth running.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


# ------------------------------------------------------------------------------------------ CLI
# The parser comes before the openvino import: `--help` must work in an interpreter that has neither
# openvino nor torch on its path - the notebook's kernel gets openvino from the environment it starts
# in, and nothing else here needs it.
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fold the VAE encoder's dead depth taps, in place.")
    ap.add_argument("xml", help="the VAE IR xml; its .bin is expected beside it and is rewritten too")
    ap.add_argument("--keep-fp16-archive", action="store_true", help="keep the pre-fold pair as <stem>.prefold.*")
    return ap.parse_args()


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if not _argv or {"-h", "--help"} & set(_argv):
        parse_args()  # usage/help without openvino


import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402


def _env_keep_archive() -> bool:
    """`FWAM_KEEP_FP16_ARCHIVE=1`: keep the graph a transform replaces (default: drop it)."""
    return os.environ.get("FWAM_KEEP_FP16_ARCHIVE", "").strip().lower() not in ("", "0", "false", "no", "off")


# ------------------------------------------------------------------------------- mini evaluator
class Ev:
    """Evaluates the constant sub-graphs we meet as Pad pad-amount producers."""

    def __init__(self):
        self.cache = {}
        self.hits = []

    def val(self, out):
        key = (out.get_node().get_instance_id(), out.get_index())
        if key in self.cache:
            return self.cache[key]
        n = out.get_node()
        t = n.get_type_name()
        v = self._eval(n, t, out)
        self.cache[key] = v
        self.hits.append(t)
        return v

    def ins(self, n):
        return [self.val(n.input(i).get_source_output()) for i in range(n.get_input_size())]

    def _eval(self, n, t, out):
        if t == "Constant":
            return np.array(n.get_data())
        a = n.get_attributes()
        if t == "Convert":
            v = self.val(n.input(0).get_source_output())
            tname = str(out.get_element_type())
            np_dt = {"f16": np.float16, "f32": np.float32, "f64": np.float64, "i8": np.int8, "u8": np.uint8, "i32": np.int32, "i64": np.int64}.get(tname)
            return v.astype(np_dt) if np_dt is not None else v
        if t == "ShapeOf":
            return np.array(self.val(n.input(0).get_source_output()).shape, dtype=np.int64)
        if t == "ConstantOfShape":
            shape = self.val(n.input(0).get_source_output()).astype(np.int64)
            fill = 0
            if n.get_input_size() > 1:
                fill = self.val(n.input(1).get_source_output()).ravel()[0]
            return np.full(shape, fill, dtype=np.float32 if "f32" in str(out.get_element_type()) else np.int64)
        if t == "Broadcast":
            d = self.val(n.input(0).get_source_output())
            shp = self.val(n.input(1).get_source_output()).astype(np.int64)
            mode = a.get("broadcast_spec", a.get("mode", "NUMPY"))
            if str(mode).lower().endswith("explicit"):
                ax = self.val(n.input(2).get_source_output()).astype(np.int64)
                s = [1] * len(shp)
                for i, ax_i in enumerate(ax):
                    s[int(ax_i)] = d.shape[i]
                d = d.reshape(s)
            return np.broadcast_to(d, tuple(int(x) for x in shp)).copy()
        if t == "Concat":
            return np.concatenate(self.ins(n), axis=int(a.get("axis", 0)))
        if t == "Reshape":
            d = self.val(n.input(0).get_source_output())
            shp = [int(x) for x in self.val(n.input(1).get_source_output()).ravel()]
            if a.get("special_zero", False):
                shp = list(d.shape)
                raw = [int(x) for x in self.val(n.input(1).get_source_output()).ravel()]
                shp = [d.shape[i] if r == 0 else r for i, r in enumerate(raw)]
            return d.reshape(shp)
        if t == "Squeeze":
            d = self.val(n.input(0).get_source_output())
            if n.get_input_size() > 1:
                ax = tuple(int(x) for x in self.val(n.input(1).get_source_output()).ravel())
            else:
                ax = tuple(int(x) for x in a.get("axes", []))
            return np.squeeze(d, axis=ax) if ax else np.squeeze(d)
        if t == "Unsqueeze":
            d = self.val(n.input(0).get_source_output())
            ax = self.val(n.input(1).get_source_output()).ravel() if n.get_input_size() > 1 else a.get("axes", [])
            for ax_i in sorted(int(x) for x in ax):
                d = np.expand_dims(d, ax_i)
            return d
        if t == "Transpose":
            d = self.val(n.input(0).get_source_output())
            order = self.val(n.input(1).get_source_output()).ravel() if n.get_input_size() > 1 else a.get("order", [])
            return np.transpose(d, axes=[int(x) for x in order])
        if t == "Slice":
            d = self.val(n.input(0).get_source_output())
            v = [self.val(n.input(i).get_source_output()) for i in range(1, n.get_input_size())]
            start = np.atleast_1d(v[0]).astype(np.int64)
            stop = np.atleast_1d(v[1]).astype(np.int64)
            step = np.atleast_1d(v[2]).astype(np.int64) if len(v) > 2 else np.ones_like(start)
            axes = np.atleast_1d(v[3]).astype(np.int64) if len(v) > 3 else np.arange(len(start))
            INT64_MAX = 2**63 - 1
            INT64_MIN = -(2**63)
            idx = [slice(None)] * d.ndim
            for s, e, st, ax in zip(start, stop, step, axes):
                ax = int(ax) % d.ndim
                if e == INT64_MIN:
                    e = None if st > 0 else INT64_MIN + 1
                idx[ax] = slice(int(s), None if e is None or e >= INT64_MAX else int(e), int(st))
            return d[tuple(idx)]
        if t == "Split":
            d = self.val(n.input(0).get_source_output())
            axis = int(a.get("axis", 0))
            k = int(a.get("num_splits", 0) or 0)
            if k <= 0 and n.get_input_size() > 1:  # lengths given as a 1-D input
                lens = [int(x) for x in self.val(n.input(1).get_source_output()).ravel()]
            else:
                k = k or 2
                lens = [d.shape[axis] // k] * k
            parts = np.split(d, np.cumsum(lens)[:-1], axis=axis)
            return parts[int(out.get_index())]
        if t == "Gather":
            d = self.val(n.input(0).get_source_output())
            i = self.val(n.input(1).get_source_output()).astype(np.int64)
            return np.take(d, i, axis=int(a.get("axis", 0)))
        if t in ("Add", "Subtract", "Multiply", "Divide"):
            x, y = self.ins(n)[:2]
            return {"Add": np.add, "Subtract": np.subtract, "Multiply": np.multiply, "Divide": np.divide}[t](x, y)
        raise RuntimeError(f"mini-evaluator: unsupported op {t} ({n.get_friendly_name()})")


def pad_amounts(pad_node, ev=None):
    """(pads_begin, pads_end) as python int lists."""
    ev = ev or Ev()
    tot = []
    for i in (1, 2):
        v = ev.val(pad_node.input(i).get_source_output())
        tot.append([int(x) for x in np.ravel(v)])
    return tot[0], tot[1]


# ---------------------------------------------------------------------- helpers
def macs(node, filt_shape):
    """MACs = out_elems * (per-output-channel taps) = prod(out) * prod(filters[1:]).

    filters are [O, I/g, kd, ky, kx] (GroupConvolution: [g, O/g, I/g, kd, ky, kx]); the
    output element count already contains O (or g*O/g), so only filters[1:] is missing."""
    o = [int(x) for x in node.output(0).get_partial_shape().get_shape()]
    return int(np.prod(o)) * int(np.prod(filt_shape[1:]))


def depth_kernel_axis(conv):
    return 3 if conv.get_type_name() == "GroupConvolution" else 2


def get_pads(conv):
    a = conv.get_attributes()
    return ([int(x) for x in a["pads_begin"]], [int(x) for x in a["pads_end"]])


def convs(model):
    return [o for o in model.get_ops() if o.get_type_name() in ("Convolution", "GroupConvolution")]


def conv_macs(model):
    return sum(macs(c, [int(x) for x in c.input(1).get_source_output().get_partial_shape().get_shape()]) for c in convs(model))


def depth_pad_conv(conv, ev):
    """True if `conv` is a rank-5 Conv3D with kernel[0]==3 on a depth-only-padded D=1 input.

    This is exactly the shape the fold removes, so after a successful fold it must be False
    for every convolution in the model -- that is the assertion the exporter makes.
    """
    if len(conv.input(0).get_partial_shape()) != 5:
        return False
    fshape = [int(x) for x in conv.input(1).get_source_output().get_partial_shape().get_shape()]
    if fshape[depth_kernel_axis(conv)] != 3:
        return False
    prod = conv.input(0).get_source_output().get_node()
    if prod.get_type_name() != "Pad":
        return False
    in_shape = [int(x) for x in prod.input(0).get_partial_shape().get_shape()]
    if len(in_shape) < 3 or in_shape[2] != 1:
        return False
    try:
        pb, pe = pad_amounts(prod, ev)
    except Exception:  # noqa: BLE001
        return False
    return len(pb) == 5 and len(pe) == 5 and pb[0] == pb[1] == 0 and pe[0] == pe[1] == 0


def remaining_depth_taps(model, ev=None):
    """Names of convolutions that STILL have a kd==3 depth tap on a D=1 padded input."""
    ev = ev or Ev()
    return [c.get_friendly_name() for c in convs(model) if depth_pad_conv(c, ev)]


# -------------------------------------------------------------------- the fold
def fold_graph(model, log=print):
    """Fold every dead-depth-tap convolution of `model` in place; no file I/O.

    Returns {"model", "mac_before", "mac_after", "folded", "skipped", "details"} where
    `skipped` is [(conv name, reason, GMAC)] for the convolutions left alone.
    """
    ev = Ev()
    mac_before = mac_after = 0
    folded = 0
    skipped = []
    details = []

    def note(s=""):
        details.append(s)
        log(s)

    note("=== per-node ===")
    for conv in list(model.get_ops()):
        if conv.get_type_name() not in ("Convolution", "GroupConvolution"):
            continue
        filt = conv.input(1).get_source_output()
        fshape = [int(x) for x in filt.get_partial_shape().get_shape()]
        kaxis = depth_kernel_axis(conv)
        kd = fshape[kaxis]
        rank = len(conv.input(0).get_partial_shape())
        mb = macs(conv, fshape)
        mac_before += mb
        if rank != 5 or kd != 3:
            mac_after += mb
            skipped.append((conv.get_friendly_name(), f"rank={rank} kd={kd}", mb))
            continue
        src_out = conv.input(0).get_source_output()
        prod = src_out.get_node()
        if prod.get_type_name() != "Pad":
            skipped.append((conv.get_friendly_name(), "input is not a Pad", mb))
            mac_after += mb
            continue
        pb, pe = pad_amounts(prod, ev)
        in_shape = [int(x) for x in prod.input(0).get_partial_shape().get_shape()]
        pad_out = [int(x) for x in prod.output(0).get_partial_shape().get_shape()]
        cpads = get_pads(conv)
        strides = [int(x) for x in conv.get_attributes()["strides"]]
        dils = [int(x) for x in conv.get_attributes()["dilations"]]
        auto_pad = str(conv.get_attributes()["auto_pad"])
        ok = (
            len(pb) == 5
            and len(pe) == 5
            and len(cpads[0]) == 3 == len(cpads[1])
            and pb[0] == pb[1] == 0
            and pe[0] == pe[1] == 0
            and in_shape[0] == 1
            and in_shape[2] == 1
            and auto_pad.lower() == "explicit"
            and strides[0] == 1
        )
        if not ok:
            skipped.append((conv.get_friendly_name(), f"pad/attr mismatch {pb}{pe} {auto_pad}", mb))
            mac_after += mb
            continue
        p = pb[2]
        # the single frame must sit at depth index p of the padded tensor
        assert pad_out[2] == 1 + pb[2] + pe[2], (pad_out, pb, pe)
        # conv pads_begin/end are per-SPATIAL-dim (len 3 for a 3-D conv); the Pad op's are
        # full-rank (len 5, dims N,C,D,H,W).  The convolution now does the spatial padding
        # itself, so its new pads = Pad's spatial pads + its own previous pads (depth -> 0).
        new_pb = [0, cpads[0][1] + pb[3], cpads[0][2] + pb[4]]
        new_pe = [0, cpads[1][1] + pe[3], cpads[1][2] + pe[4]]

        # ---- slice the filter Constant (exact) -----------------------------
        wnode = filt.get_node()
        wdt = filt.get_element_type()
        if wnode.get_type_name() == "Convert":  # f16 Constant -> Convert -> f32
            bnode = wnode.input(0).get_source_output().get_node()
            assert bnode.get_type_name() == "Constant", bnode.get_type_name()
            w = np.array(bnode.get_data())
            slicer = np.ascontiguousarray(np.take(w, [p], axis=kaxis))
            new_const = ov.opset1.constant(slicer)
            filters = ov.opset1.convert(new_const, wdt).output(0)
        elif wnode.get_type_name() == "Constant":
            w = np.array(wnode.get_data())
            slicer = np.ascontiguousarray(np.take(w, [p], axis=kaxis))
            filters = ov.opset1.constant(slicer).output(0)
        else:
            raise RuntimeError(f"unexpected filter producer {wnode.get_type_name()}")
        assert slicer.dtype == w.dtype, (slicer.dtype, w.dtype)

        # ---- rebuild the convolution --------------------------------------
        data = prod.input(0).get_source_output()  # bypass the (now useless) Pad
        if conv.get_type_name() == "Convolution":
            new = ov.opset1.convolution(data, filters, strides, new_pb, new_pe, dils)
        else:
            new = ov.opset1.group_convolution(data, filters, strides, new_pb, new_pe, dils)
        new.set_friendly_name(conv.get_friendly_name() + "/fold")
        conv.output(0).replace(new.output(0))

        fnew = list(slicer.shape)
        ma = macs(new, fnew)
        mac_after += ma
        folded += 1
        note(
            f"{conv.get_friendly_name()}\n"
            f"   in {prod.input(0).get_partial_shape()} ->pad {pb}/{pe}-> {prod.output(0).get_partial_shape()}"
            f"  live tap p={p}\n"
            f"   W {fshape} -> {fnew}   kernel [{kd},{fshape[kaxis+1]},{fshape[kaxis+2]}] -> [1,{fnew[kaxis+1]},{fnew[kaxis+2]}]\n"
            f"   pads {cpads[0]}/{cpads[1]} + pad {pb}/{pe} -> {new_pb}/{new_pe}\n"
            f"   MAC {mb/1e9:8.3f} -> {ma/1e9:8.3f} GMAC   (running total {mac_after/1e9:8.3f})"
        )

    note("=== skipped (not folded) ===")
    for name, why, mb in skipped:
        note(f"  {name}  [{why}]  {mb/1e9:.3f} GMAC")
    note(
        "MAC total before = %.3f GMAC   after = %.3f GMAC   reduction %.2fx  folded=%d"
        % (mac_before / 1e9, mac_after / 1e9, mac_before / max(mac_after, 1e-9), folded)
    )

    return {"model": model, "mac_before": mac_before, "mac_after": mac_after, "folded": folded, "skipped": skipped, "details": details}


def verify_model(model):
    """Re-check a (saved+reloaded) model: no depth-tap convolution left, MACs as expected."""
    kd3 = []
    for o in convs(model):
        fs = [int(x) for x in o.input(1).get_source_output().get_partial_shape().get_shape()]
        if len(fs) == 5 and fs[depth_kernel_axis(o)] == 3:
            kd3.append(o.get_friendly_name())
    mac_total = conv_macs(model)
    left = remaining_depth_taps(model)
    assert not left, f"Conv3D kd=3 on a depth-only-padded D=1 input still present: {left}"
    return {"n_ops": len(model.get_ops()), "n_convs": len(convs(model)), "kd3_convs": kd3, "macs_gmac": mac_total / 1e9, "depth_taps_left": left}


# ---------------------------------------------------------------------------------------- fold
def apply_vae_fold(xml, keep_fp16_archive: bool = False, compress: bool = True, core=None, model=None) -> dict:
    """Fold the dead depth taps of the VAE IR `xml` IN PLACE and return the accounting.

    Written as a `<stem>.foldtmp.*` pair and renamed into place: the edited model may be backed by
    an mmap of the very `.bin` we replace, so writing in place would SIGBUS.  The saved bytes are
    re-read and verified (no kd=3 tap may survive, and the reloaded MAC total must match the
    in-memory fold).  An already-folded graph is detected BEFORE anything is written, so the step is
    re-runnable.  `keep_fp16_archive` (or `FWAM_KEEP_FP16_ARCHIVE=1`) parks the pre-fold pair as
    `<stem>.prefold.*`.  `core`/`model` are an optimisation for a caller that already holds the graph
    (it saves re-reading a multi-GB .bin); a model passed in must BE the graph in `xml`.
    """
    xml = Path(xml)
    bin_path = xml.with_suffix(".bin")
    assert xml.is_file(), f"{xml}: no such IR"
    assert bin_path.is_file(), f"{bin_path}: no weights beside {xml.name}"
    core = ov.Core() if core is None else core
    model = core.read_model(str(xml)) if model is None else model
    n_ops_src = len(model.get_ops())
    if not remaining_depth_taps(model):
        chk = verify_model(model)
        print(f"[fold] {xml.name}: already folded (no kd=3 tap on a D=1 input left) -- left untouched", flush=True)
        return {
            "lib": str(Path(__file__).resolve()),
            "xml": str(xml),
            "already_folded": True,
            "macs_before_gmac": round(chk["macs_gmac"], 3),
            "macs_after_gmac": round(chk["macs_gmac"], 3),
            "mac_reduction": 1.0,
            "macs_rereload_gmac": round(chk["macs_gmac"], 3),
            "convs_folded": 0,
            "convs_skipped": 0,
            "kd3_convs_remaining": chk["kd3_convs"],
            "depth_taps_left": [],
            "ops_before": n_ops_src,
            "ops_after": chk["n_ops"],
            "bin_mb": round(bin_path.stat().st_size / 1e6, 1),
            "save_s": 0.0,
        }
    stats = fold_graph(model, log=print)
    tmp_xml = xml.with_name(xml.stem + ".foldtmp.xml")
    tmp_bin = tmp_xml.with_suffix(".bin")
    t0 = time.perf_counter()
    ov.save_model(model, str(tmp_xml), compress_to_fp16=bool(compress))
    save_s = time.perf_counter() - t0
    if bool(keep_fp16_archive) or _env_keep_archive():  # a rename beside itself: no extra disk
        for src, dst in ((xml, xml.with_name(xml.stem + ".prefold.xml")), (bin_path, xml.with_name(xml.stem + ".prefold.bin"))):
            os.replace(str(src), str(dst))
    os.replace(str(tmp_xml), str(xml))
    os.replace(str(tmp_bin), str(bin_path))
    del model
    om = core.read_model(str(xml))  # the bytes that are now on disk
    chk = verify_model(om)
    assert (
        abs(chk["macs_gmac"] - stats["mac_after"] / 1e9) <= 0.02 * chk["macs_gmac"]
    ), f"{xml.name}: reloaded MACs {chk['macs_gmac']:.3f} != folded {stats['mac_after'] / 1e9:.3f} GMAC"
    return {
        "lib": str(Path(__file__).resolve()),
        "xml": str(xml),
        "already_folded": False,
        "macs_before_gmac": round(stats["mac_before"] / 1e9, 3),
        "macs_after_gmac": round(stats["mac_after"] / 1e9, 3),
        "mac_reduction": round(stats["mac_before"] / max(stats["mac_after"], 1e-9), 3),
        "macs_rereload_gmac": round(chk["macs_gmac"], 3),
        "convs_folded": stats["folded"],
        "convs_skipped": len(stats["skipped"]),
        "kd3_convs_remaining": chk["kd3_convs"],
        "depth_taps_left": chk["depth_taps_left"],
        "ops_before": n_ops_src,
        "ops_after": chk["n_ops"],
        "bin_mb": round(bin_path.stat().st_size / 1e6, 1),
        "save_s": round(save_s, 2),
    }


def main() -> None:
    args = parse_args()
    m = apply_vae_fold(args.xml, keep_fp16_archive=args.keep_fp16_archive)
    print(
        f"[fold] {Path(m['xml']).name}: ops {m['ops_before']} -> {m['ops_after']}, "
        f"{m['macs_before_gmac']:.3f} -> {m['macs_after_gmac']:.3f} GMAC ({m['mac_reduction']:.2f}x), "
        f"{m['convs_folded']} convs folded, bin {m['bin_mb']:.1f} MB, "
        f"kd3 convs left {len(m['kd3_convs_remaining'])}, depth taps left {len(m['depth_taps_left'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
