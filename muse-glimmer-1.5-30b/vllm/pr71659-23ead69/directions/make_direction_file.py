"""E112: abliteration_edit.safetensors of OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored (Apache-2.0, download it from
that Hugging Face repository) -> the direction file that VLLM_MEOW_ABL_VEC takes.
usage: python3 make_direction_file.py abliteration_edit.safetensors directions.safetensors
dir_attn/dir_mlp [52, 6656] f32 = the per-writer v (already bent for the post norm), w_attn/w_mlp [52] f32 = s.
Checks: 104 writers, unit norm, and v == normalize((1+w) * r) with r and the gains of the same file."""
import array, json, math, struct, sys
if len(sys.argv) != 3: sys.exit(__doc__)
src, dst = sys.argv[1], sys.argv[2]
b = open(src, 'rb').read(); n = struct.unpack('<Q', b[:8])[0]; h = json.loads(b[8:8 + n]); meta = h.pop('__metadata__', {})
def vec(k):
    t = h[k]; assert t['dtype'] == 'F32', (k, t['dtype']); a, e = t['data_offsets']
    x = array.array('f'); x.frombytes(b[8 + n + a:8 + n + e]); return x
L = 1 + max(int(k.split('.')[2]) for k in h if k.startswith('V.layers.')); r = vec('direction'); H = len(r)
out = {'dir_attn': array.array('f'), 'w_attn': array.array('f'), 'dir_mlp': array.array('f'), 'w_mlp': array.array('f')}
worst = 1.0; worst_norm = 0.0
for l in range(L):
    for kind in ('attn', 'mlp'):
        v = vec(f'V.layers.{l}.{kind}.V'); s = vec(f'V.layers.{l}.{kind}.s'); g = vec(f'gain.{l}.{kind}')
        assert len(v) == H and len(s) == 1
        nv = math.sqrt(sum(a * a for a in v)); worst_norm = max(worst_norm, abs(nv - 1))
        u = [a * c for a, c in zip(g, r)]; nu = math.sqrt(sum(a * a for a in u))
        worst = min(worst, abs(sum(a * c for a, c in zip(u, v))) / nu / nv)
        out['dir_' + kind].extend(v); out['w_' + kind].extend(s)
shapes = {'dir_attn': [L, H], 'w_attn': [L], 'dir_mlp': [L, H], 'w_mlp': [L]}
hdr, off, body = {'__metadata__': {'source': 'OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored c3493142 abliteration_edit.safetensors', 'recipe': str(meta.get('recipe'))}}, 0, b''
for k, a in out.items():
    raw = a.tobytes(); hdr[k] = {'dtype': 'F32', 'shape': shapes[k], 'data_offsets': [off, off + len(raw)]}; off += len(raw); body += raw
j = json.dumps(hdr).encode(); j += b' ' * (-len(j) % 8)
open(dst, 'wb').write(struct.pack('<Q', len(j)) + j + body)
print(f'layers {L} hidden {H} writers {2 * L}; |norm-1| max {worst_norm:.1e}; |cos(v, (1+w)r)| min {worst:.6f}; strengths {sorted(set(round(x, 4) for x in list(out["w_attn"]) + list(out["w_mlp"])))}; {off / 1e6:.2f} MB')
