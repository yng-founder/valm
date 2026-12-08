# valm

**Deterministic graph process compiler with dynamic state constraints and spectral cross-domain analogy matching.**

`valm` is a lightweight Python library designed to bridge symbolic reasoning and AI workflows. It finds valid multi-step process chains where numeric operating windows overlap—accounting for cumulative state shifts (`effects`)—and discovers structural analogies or contradictions across completely different domains using Magnetic Laplacian spectra.

## Why `valm`?

* **Zero-Hallucination Process Planning (`find_paths`):** Unlike pure LLMs that often suggest incompatible steps, `valm` mathematically verifies that operating ranges (e.g., `pH`, `temperature`, `budget`, `pressure`) overlap across every step in a chain.
* **Dynamic State Tracking (`effects`):** Each step can modify the environment (e.g., shifting `pH` by `+1.5` or reducing `budget` by `-500`). `valm` tracks cumulative shifts along the path and rejects chains that break downstream constraints.
* **Cross-Domain Analogy & Contradiction Detection (`find_analogies`):** Combines directed Magnetic Laplacian spectra with signed operator phase (`GENERATES`, `TRANSFORMS`, `ABSORBS`, `DESTROYS`, `BLOCKS`, `COMPRESSES`) to spot identical structural mechanisms across unrelated fields.
* **Modular Knowledge (`Cartridge`):** Decouples engine logic from domain data. Load or export domain tables in two lines using JSON, CSV, or Python dictionaries.

## Installation

```bash
pip install valm
```

*(For local development from source: `pip install -e .`)*

## Quickstart

```python
from valm import Cartridge, Step, UniversalEngine, cartridge_with_embeddings

# 1. Define transitions with operating constraints and state effects
biotech_steps = [
    Step(
        source="urea",
        action="urease_hydrolysis",
        target="ammonia",
        relation="TRANSFORMS",
        constraints={"pH": (6.0, 8.0), "temp": (20.0, 40.0)},
        effects={"pH": 0.5},  # Shifts environment pH for the next step
        cost=1.2,
    ),
    Step(
        source="ammonia",
        action="nitrification",
        target="nitrite",
        relation="GENERATES",
        constraints={"pH": (7.0, 8.2), "temp": (25.0, 35.0)},
        effects={"ammonia": -1.0},
        cost=2.0,
    ),
]

# 2. Load into the engine
engine = UniversalEngine()
cartridge = cartridge_with_embeddings(Cartridge.from_records(biotech_steps, name="biotech"))
engine.load_cartridge(cartridge)

# 3. Find feasible, cost-ranked paths
paths = engine.find_paths(start="urea", goal="nitrite", top_k=3)
for p in paths:
    print("Total Cost:", p["total_cost"])
    print("Safe Window:", p["constraints"])
    print("Net Effects:", p["effects"])

# 4. Discover cross-domain structural analogies
query = [Step("waste_gas", "capture", "clean_air", relation="BLOCKS")]
analogies = engine.find_analogies(query)
for match in analogies:
    print(match["cartridge"], match["match_score"], "Contradiction:", match["contradiction"])
```

## Core Concepts

| Component | Purpose |
| :--- | :--- |
| `Step` | Directed transition (`source` $\rightarrow$ `target`) with `relation`, numeric `constraints`, cumulative `effects`, and `cost`. |
| `Cartridge` | Portable dataset wrapper supporting `.from_json()`, `.from_csv()`, `.to_json()`, and `.to_csv()`. |
| `UniversalEngine` | Core graph compiler exposing `find_paths()` (constrained routing) and `find_analogies()` (spectral matching). |
| Canonical Relations | Positive (`+1`): `GENERATES`, `TRANSFORMS`, `ABSORBS`. Negative (`-1`): `DESTROYS`, `BLOCKS`, `COMPRESSES`. |

## Running Tests

```bash
python -m unittest discover tests
```

## License

MIT License