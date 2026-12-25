#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import re
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_FMHA_EXAMPLE = os.path.normpath(
    os.path.join(_HERE, "..", "..", "..", "example", "ck_tile", "01_fmha")
)
sys.path.insert(0, _FMHA_EXAMPLE)

from codegen.ops.fmha_fwd_splitkv import (  # noqa: E402
    get_fwd_splitkv_api_trait,
    get_fwd_splitkv_blobs,
)

_GFX1100_KERNELS = get_fwd_splitkv_blobs(["gfx1100"], "", 0, "simplified", [-1])


def _paged_trait(bn0: int):
    # The dispatch entry codegen emits for a paged gfx1100 hdim128 kernel with
    # this bn0. pagecheck does not read the combine tile, so any width will do.
    kernel = next(
        k
        for k in _GFX1100_KERNELS
        if k.F_pipeline.F_pagedkv == "t" and k.F_hdim == 128 and k.F_tile.F_bn0 == bn0
    )
    return get_fwd_splitkv_api_trait(kernel, bn1comb=32)


class SplitKvPageCheckTest(unittest.TestCase):
    def test_non_merge_tile_requires_page_aligned_origins(self):
        trait = _paged_trait(64)
        self.assertFalse(trait.page_shorter_than_tile)
        self.assertEqual(
            trait.pagecheck,
            "64 <= a.page_block_size && a.page_block_size % 64 == 0",
        )

    def test_merge_tile_requires_half_tile_aligned_pages(self):
        trait = _paged_trait(32)
        self.assertTrue(trait.page_shorter_than_tile)
        self.assertEqual(
            trait.pagecheck,
            "32 <= 2 * a.page_block_size && a.page_block_size % 16 == 0",
        )

    def test_merge_tile_keeps_its_device_constraint(self):
        trait = _paged_trait(32)
        self.assertEqual(
            str(trait.constraint),
            'device_name.compare(0, 7, "gfx1100") == 0',
        )


class SplitKvCrossPageTileTest(unittest.TestCase):
    def test_cross_page_tile_is_generated_for_paged_kv_only(self):
        # Non-paged dispatch always reaches the bn0=64 tile listed first, so a
        # non-paged cross-page instance would be compiled and never selected.
        cross_page = [k for k in _GFX1100_KERNELS if k.F_tile.F_page_shorter_than_tile]
        self.assertTrue(cross_page)
        self.assertEqual(
            {k.F_pipeline.F_pagedkv for k in cross_page},
            {"t"},
        )


class SplitKvSchedTest(unittest.TestCase):
    """The gfx125 D64 prefill tile whose splits combine in one workgroup cluster."""

    def _kernels(self, receipt=0, mask_impl="simplified", dims=(-1,)):
        return get_fwd_splitkv_blobs(["gfx1250"], "", receipt, mask_impl, list(dims))

    def test_sched_inventory(self):
        for receipt in (0, 600):
            sched = [
                k
                for k in self._kernels(receipt)
                if getattr(k.F_pipeline, "tag", None) == "qr_tdm_sched"
            ]
            self.assertEqual(
                sorted(
                    (k.F_dtype, k.F_pipeline.F_mask, k.F_pipeline.F_sink) for k in sched
                ),
                sorted(
                    (dtype, mask, sink)
                    for dtype in ("bf16", "fp16")
                    for mask in ("s_no", "s_mask")
                    for sink in ("f", "t")
                ),
            )
            for k in sched:
                self.assertEqual((k.F_hdim, k.F_mode), (64, "batch"))
                self.assertEqual((k.F_tile.F_bm0, k.F_tile.F_bn0), (128, 128))
                self.assertEqual(
                    (
                        k.F_pipeline.F_logits,
                        k.F_pipeline.F_bias,
                        k.F_pipeline.F_lse,
                        k.F_pipeline.F_pagedkv,
                    ),
                    ("f", "no", "t", "f"),
                )

    def test_sched_is_not_emitted_for_the_generic_mask(self):
        self.assertFalse(
            [
                k
                for k in self._kernels(mask_impl="generic", dims=(64,))
                if getattr(k.F_pipeline, "tag", None) == "qr_tdm_sched"
            ]
        )

    def test_sched_renders_one_split_pattern_and_leaves_decode(self):
        sched = [
            k
            for k in self._kernels(dims=(64,))
            if getattr(k.F_pipeline, "tag", None) == "qr_tdm_sched"
        ]
        self.assertTrue(sched)
        for k in sched:
            # The pipeline always takes uneven splits: a second kernel would be a duplicate.
            traits = re.sub(r"\s+", "", k.template.split("fmha_pipeline_problem")[0])
            self.assertIn("true,kMergeNumHeadGroupsSeqLenQ,", traits)
            self.assertIn("a.max_seqlen_q < 2 ||", k.template)

    def test_sched_sources_use_expert_scheduling(self):
        flags = os.path.join(_FMHA_EXAMPLE, "cmake", "fmha_fwd_source_flags.cmake")
        name = next(
            k.filename
            for k in self._kernels(dims=(64,))
            if getattr(k.F_pipeline, "tag", None) == "qr_tdm_sched"
        )
        for source, expected in (
            (name, True),
            (name.replace("qr_tdm_sched", "qr_tdm"), False),
        ):
            script = (
                f'include("{flags}")\n'
                f'ck_tile_fmha_fwd_get_source_compile_options("{source}" out)\n'
                'message("${out}")\n'
            )
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "flags.cmake")
                with open(path, "w") as f:
                    f.write(script)
                out = subprocess.run(
                    ["cmake", "-P", path], capture_output=True, text=True, check=True
                ).stderr
            self.assertEqual("-amdgpu-expert-scheduling-mode" in out, expected, source)

    def test_sched_contract_and_order(self):
        # Dispatch takes the first hit in emission order, so sched goes ahead of the qr_tdm
        # entries with the same traits, and leaves them what it does not support: decode, no
        # output pointer, the sink tokens of a window mask, more splits than a cluster holds.
        kernels = self._kernels(dims=(64,))
        for k in kernels:
            if k.F_pipeline.tag != "qr_tdm_sched":
                continue
            constraint = str(k.F_tile.F_constraint)
            for term in (
                "a.max_seqlen_q > 1",
                "a.o_ptr != nullptr",
                "a.sink_size == 0",
                "2 <= a.num_splits",
                "a.num_splits <= 16",
            ):
                self.assertIn(term, constraint)
            trait = get_fwd_splitkv_api_trait(k, bn1comb=32)
            self.assertIn(constraint, str(trait.constraint))
            fallback = [
                i
                for i, other in enumerate(kernels)
                if other.F_pipeline.tag == "qr_tdm"
                and other.F_dtype == k.F_dtype
                and other.F_mode == "batch"
                and other.F_pipeline.F_logits == "f"
                and other.F_pipeline.F_bias == "no"
                and other.F_pipeline.F_pagedkv == "f"
                and other.F_pipeline.F_mask == k.F_pipeline.F_mask
                and other.F_pipeline.F_sink == k.F_pipeline.F_sink
            ]
            self.assertTrue(fallback)
            self.assertLess(kernels.index(k), min(fallback))


if __name__ == "__main__":
    unittest.main()
