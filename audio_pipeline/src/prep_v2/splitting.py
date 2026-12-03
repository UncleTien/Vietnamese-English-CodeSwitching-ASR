"""Group-based, deterministic dataset splitting (channel-connected groups, duplicate-transcript links), 80/10/10 by duration.
Groups are NEVER broken to hit the ratio. Not speaker-disjoint (no speaker metadata). Gipbench is never consulted."""
import collections, hashlib

class UF:
    def __init__(self): self.p = {}
    def add(self, x): self.p.setdefault(x, x)
    def find(self, x):
        self.add(x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra: ra, rb = rb, ra
            self.p[rb] = ra   # smaller key is the root => deterministic

def build_groups(records, link_duplicate_transcripts=True):
    """Union videos with every distinct channel_id seen in them; link videos that share an identical normalised transcript.
    Returns {sample_id: group_id}. Records without youtube_id become singleton groups."""
    uf = UF()
    node = {}
    by_text = collections.defaultdict(list)
    for r in records:
        sid = r["sample_id"]
        v = r.get("youtube_id")
        vn = ("v:" + v) if v else ("s:" + str(sid))
        node[sid] = vn; uf.add(vn)
        for cid in r.get("_channel_ids_in_video", [r.get("channel_id")]):
            if cid:
                uf.union(vn, "c:" + cid)
        if link_duplicate_transcripts and r.get("normalized_text"):
            by_text[r["normalized_text"]].append(vn)
    if link_duplicate_transcripts:
        for nodes in by_text.values():
            for other in nodes[1:]:
                uf.union(nodes[0], other)
    members = collections.defaultdict(list)
    for sid, vn in node.items():
        members[uf.find(vn)].append(sid)
    gid = {}
    for root, sids in members.items():
        g = "grp_" + hashlib.sha1(root.encode("utf-8")).hexdigest()[:12]
        for s in sids: gid[s] = g
    return gid

def assign_splits(group_stats, ratios, seed, balance_key="duration"):
    """group_stats: {group_id: {'duration': float, 'n': int}}. Greedy largest-first by deficit; ties by seeded hash.
    Deterministic for identical input/config/seed. Returns {group_id: split}."""
    total = sum(g[balance_key] for g in group_stats.values())
    names = list(ratios)
    target = {s: ratios[s] * total for s in names}
    cur = {s: 0.0 for s in names}
    def h(g): return hashlib.sha256(f"{seed}|{g}".encode()).hexdigest()
    order = sorted(group_stats, key=lambda g: (-round(group_stats[g][balance_key], 6), h(g)))
    out = {}
    for g in order:
        w = group_stats[g][balance_key]
        # pick the split whose relative deficit after adding is smallest (most under-filled first)
        best = min(names, key=lambda s: ((cur[s] + w) / target[s] if target[s] else 9e9, h(g + s)))
        out[g] = best; cur[best] += w
    return out
