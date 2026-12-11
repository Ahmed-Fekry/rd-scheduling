"""Datacenter network topology, edge weights, graph Laplacian and path metrics."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree
import networkx as nx


@dataclass
class Topology:
    """Weighted undirected network.  Node = datacenter / rack / server.

    edges   : (E,2) int array, i<j, no duplicates
    lat_ms  : (E,)  one-way link latency in milliseconds
    bw_gbps : (E,)  link bandwidth in Gbit/s
    coords  : (N,2) positions in [0,1]^2 (used only to synthesise latencies / ambient / carbon phase;
              the RD dynamics themselves never use coordinates -- only the graph Laplacian)
    """
    n: int
    edges: np.ndarray
    lat_ms: np.ndarray
    bw_gbps: np.ndarray
    coords: np.ndarray
    name: str = "custom"
    # filled by build()
    W: sp.csr_matrix = field(init=False, repr=False, default=None)
    L: sp.csr_matrix = field(init=False, repr=False, default=None)
    hops: np.ndarray = field(init=False, repr=False, default=None)
    lat_path: np.ndarray = field(init=False, repr=False, default=None)      # ms
    inv_bw_path: np.ndarray = field(init=False, repr=False, default=None)   # seconds per GB
    nbrs: list = field(init=False, repr=False, default=None)

    # ------------------------------------------------------------------ build
    def build(self, lat_scale: float | None = None, bw_scale: float | None = None,
              normalize: bool = True) -> "Topology":
        n, e = self.n, self.edges
        lat_scale = lat_scale or float(np.mean(self.lat_ms))
        bw_scale = bw_scale or float(np.mean(self.bw_gbps))
        # edge weight w_ij = (b_ij / b_ref) * exp(-lat_ij / lat_ref): large for fast, low-latency links
        w = (self.bw_gbps / bw_scale) * np.exp(-self.lat_ms / lat_scale)

        def sym(vals):
            return sp.coo_matrix((np.r_[vals, vals], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                 shape=(n, n)).tocsr()

        W = sym(w)
        if normalize:   # max weighted degree = 1  =>  lambda_max(L) <= 2
            W = W / max(float(W.sum(1).max()), 1e-12)
        self.W = sp.csr_matrix(W)
        deg = np.asarray(self.W.sum(1)).ravel()
        self.L = sp.csr_matrix(sp.diags(deg) - self.W)
        self.nbrs = [self.W.indices[self.W.indptr[i]:self.W.indptr[i + 1]].copy() for i in range(n)]
        # all-pairs path metrics (control-plane quantities; each node only needs its own row in practice)
        self.hops = shortest_path(sym(np.ones(len(e))), unweighted=True, directed=False).astype(np.int32)
        self.lat_path = shortest_path(sym(self.lat_ms), directed=False)
        self.inv_bw_path = shortest_path(sym(8.0 / self.bw_gbps), directed=False)  # s/GB (8 Gbit per GB)
        return self

    def laplacian_spectrum(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.L.toarray())

    @property
    def max_degree(self) -> int:
        return int(max(len(x) for x in self.nbrs))

    @property
    def avg_degree(self) -> float:
        return float(np.mean([len(x) for x in self.nbrs]))

    def transfer_seconds(self, src, dst, gb):
        return self.lat_path[src, dst] / 1000.0 + gb * self.inv_bw_path[src, dst]


# ---------------------------------------------------------------------- builders
def _finalize(n, edges, coords, rng, name, lat_base=2.0, lat_per_unit=60.0,
              bw_choices=(10.0, 40.0, 100.0)) -> Topology:
    E = np.array(sorted({(min(a, b), max(a, b)) for a, b in edges if a != b}), dtype=int)
    d = np.linalg.norm(coords[E[:, 0]] - coords[E[:, 1]], axis=1)
    lat = lat_base + lat_per_unit * d * rng.uniform(0.8, 1.2, len(E))
    bw = rng.choice(bw_choices, size=len(E), p=[0.3, 0.4, 0.3])
    return Topology(n, E, lat, bw, coords, name).build()


def make_topology(kind: str, n: int, seed: int = 0, **kw) -> Topology:
    """kind in {'ring','grid','geo_knn','scale_free','small_world'}"""
    rng = np.random.default_rng(seed)
    if kind == "ring":
        edges = [(i, (i + 1) % n) for i in range(n)]
        ang = 2 * np.pi * np.arange(n) / n
        coords = 0.5 + 0.5 * np.c_[np.cos(ang), np.sin(ang)]
    elif kind == "grid":
        s = int(np.ceil(np.sqrt(n)))
        edges = []
        for i in range(n):
            r, c = divmod(i, s)
            if c + 1 < s and i + 1 < n:
                edges.append((i, i + 1))
            if i + s < n:
                edges.append((i, i + s))
        coords = np.array([[(i // s) / max(s - 1, 1), (i % s) / max(s - 1, 1)] for i in range(n)])
    elif kind == "geo_knn":
        coords = rng.uniform(0, 1, (n, 2))
        k = kw.get("k", 4)
        D = np.linalg.norm(coords[:, None] - coords[None], axis=2)
        edges = []
        for i in range(n):
            for j in np.argsort(D[i])[1:k + 1]:
                edges.append((i, int(j)))
        mst = minimum_spanning_tree(sp.csr_matrix(D)).tocoo()       # guarantees connectivity
        edges += list(zip(mst.row.tolist(), mst.col.tolist()))
    elif kind == "scale_free":
        G = nx.barabasi_albert_graph(n, kw.get("m", 2), seed=seed)
        edges, coords = list(G.edges()), rng.uniform(0, 1, (n, 2))
    elif kind == "small_world":
        G = nx.connected_watts_strogatz_graph(n, kw.get("k", 4), kw.get("p", 0.1), seed=seed)
        edges = list(G.edges())
        ang = 2 * np.pi * np.arange(n) / n
        coords = 0.5 + 0.5 * np.c_[np.cos(ang), np.sin(ang)]
    else:
        raise ValueError(f"unknown topology {kind}")
    return _finalize(n, edges, coords, rng, kind)


def topology_from_edge_list(edges, lat_ms, bw_gbps, coords=None, name="custom") -> Topology:
    """Build a topology from measured / trace-derived links (e.g. Alibaba machine->rack->cluster tables)."""
    edges = np.asarray(edges, dtype=int)
    n = int(edges.max()) + 1
    coords = np.random.default_rng(0).uniform(0, 1, (n, 2)) if coords is None else coords
    return Topology(n, edges, np.asarray(lat_ms, float), np.asarray(bw_gbps, float), coords, name).build()
