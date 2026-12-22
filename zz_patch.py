"""Temporary diagnosis: rewrite the clipped exit of the sampled selection shader."""
import sys
p = "crates/iletki-3d/src/shaders/mesh3d_select_sampled.wgsl"
s = open(p).read()
kind = sys.argv[1]
i = s.index("@fragment\nfn fs_lit_select_sampled(")
j = s.index("@fragment\nfn fs_edge_select_sampled(")
f = s[i:j]
if kind == "index":
    f = f.replace("    @builtin(front_facing) is_front: bool,\n",
                  "    @builtin(front_facing) is_front: bool,\n    @builtin(sample_index) at: u32,\n")
    f = f.replace("if (iletki_is_clipped(in.sample_pos_rel)) {", "if (iletki_is_clipped(in.sample_pos_rel) || at > 7u) {")
else:
    s = s.replace("@fragment\nfn fs_lit_select_sampled(", """struct SampledLitSelectOut {
    @location(0) color: vec4<f32>,
    @location(1) slot_id: vec2<u32>,
    @builtin(sample_mask) mask: u32,
};

@fragment
fn fs_lit_select_sampled(""")
    old = "    if (iletki_is_clipped(in.sample_pos_rel)) {\n        discard;\n    }\n"
    assert old in f
    f2 = f.replace(old, "    let cut = iletki_is_clipped(in.sample_pos_rel);\n" + ("" if kind == "mask" else "    if (cut) {\n        discard;\n    }\n"))
    f2 = f2.replace("LitSelectOut", "SampledLitSelectOut")
    f2 = f2.replace("        pack_slot_id(in.slot_id),\n", "        pack_slot_id(in.slot_id),\n        select(0xffffffffu, 0u, cut),\n")
    s = s.replace(f, f2)
    f = f2
i = s.index("@fragment\nfn fs_lit_select_sampled(")
j = s.index("@fragment\nfn fs_edge_select_sampled(")
open(p, "w").write(s[:i] + f + s[j:])
