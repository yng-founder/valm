from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from valm import (
    Cartridge,
    Step,
    UniversalEngine,
    cartridge_with_embeddings,
    hash_text_embedding,
)
from valm.spectral import (
    compute_auto_phase,
    magnetic_laplacian_spectrum,
    valm_interference,
)


class UniversalEngineTests(unittest.TestCase):
    def test_find_paths_intersects_all_step_ranges(self):
        engine = UniversalEngine(
            [
                Step(
                    "urea",
                    "urease",
                    "ammonia",
                    relation="TRANSFORMS",
                    constraints={"pH": (6.5, 8), "temp": (20, 40)},
                ),
                Step(
                    "ammonia",
                    "oxidation",
                    "nitrite",
                    relation="GENERATES",
                    constraints={"pH": (7, 7.5), "temp": (25, 35)},
                ),
            ]
        )

        paths = engine.find_paths("urea", "nitrite")

        self.assertEqual(len(paths), 1)
        self.assertEqual(
            paths[0]["constraints"],
            {"pH": (7.0, 7.5), "temp": (25.0, 35.0)},
        )
        self.assertEqual([step.action for step in paths[0]["steps"]], ["urease", "oxidation"])

    def test_find_paths_rejects_non_overlapping_constraint_windows(self):
        engine = UniversalEngine(
            [
                Step(
                    "urea",
                    "acid urease",
                    "ammonia",
                    constraints={"pH": (4, 5)},
                ),
                Step(
                    "ammonia",
                    "alkaline oxidation",
                    "nitrite",
                    constraints={"pH": (8, 9)},
                ),
            ]
        )

        self.assertEqual(engine.find_paths("urea", "nitrite"), [])

    def test_find_paths_rejects_windows_incompatible_with_prior_effects(self):
        engine = UniversalEngine(
            [
                Step(
                    "start",
                    "raise pH",
                    "middle",
                    constraints={"pH": (6, 7)},
                    effects={"pH": 1.5},
                ),
                Step(
                    "middle",
                    "continue",
                    "goal",
                    constraints={"pH": (7.5, 8.5)},
                ),
                Step(
                    "middle",
                    "incompatible continuation",
                    "goal",
                    constraints={"pH": (6, 7)},
                ),
            ]
        )

        paths = engine.find_paths("start", "goal")

        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0]["constraints"], {"pH": (6.0, 7.0)})
        self.assertEqual(paths[0]["effects"], {"pH": 1.5})
        self.assertEqual(
            engine.find_paths(
                "start",
                "goal",
                required_constraints={"pH": (6, 7)},
            ),
            [],
        )

    def test_required_constraints_filter_and_clip_safe_window(self):
        engine = UniversalEngine(
            [
                Step(
                    "problem",
                    "reduce pressure",
                    "intermediate",
                    constraints={"pressure": (4, 9)},
                ),
                Step(
                    "intermediate",
                    "increase output",
                    "solution",
                    constraints={"pressure": (6, 10)},
                ),
            ]
        )

        accepted = engine.find_paths(
            "problem",
            "solution",
            required_constraints={"pressure": (7, 8), "cost": (10, 30)},
        )
        rejected = engine.find_paths(
            "problem", "solution", required_constraints={"pressure": (11, 12)}
        )

        self.assertEqual(
            accepted[0]["constraints"],
            {"pressure": (7.0, 8.0), "cost": (10.0, 30.0)},
        )
        self.assertEqual(rejected, [])

    def test_max_steps_limits_path_search(self):
        engine = UniversalEngine(
            [
                Step("a", "one", "b"),
                Step("b", "two", "c"),
                Step("c", "three", "d"),
            ]
        )

        self.assertEqual(engine.find_paths("a", "d", max_steps=2), [])
        self.assertEqual(len(engine.find_paths("a", "d", max_steps=3)), 1)

    def test_cartridge_loads_records_json_and_csv(self):
        cartridge = Cartridge.from_records(
            [
                {
                    "source": "a",
                    "action": "transform",
                    "target": "b",
                    "relation": "ABSORBS",
                    "constraints": {"pH": [6.5, 7.5]},
                    "metadata": {"source_id": "paper-1"},
                    "effects": {"budget": -2.0},
                    "cost": 0.25,
                }
            ],
            name="test-domain",
        )
        engine = UniversalEngine()

        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "data.json"
            csv_path = Path(directory) / "data.csv"
            cartridge.to_json(json_path)
            cartridge.to_csv(csv_path)

            loaded_json = Cartridge.from_json(json_path)
            loaded_csv = Cartridge.from_csv(csv_path)

        self.assertEqual(loaded_json.steps[0].constraints, {"pH": (6.5, 7.5)})
        self.assertEqual(loaded_json.steps[0].relation, "ABSORBS")
        self.assertEqual(loaded_json.steps[0].effects, {"budget": -2.0})
        self.assertEqual(loaded_json.steps[0].cost, 0.25)
        self.assertEqual(loaded_csv.steps[0].relation, "ABSORBS")
        self.assertEqual(loaded_csv.steps[0].effects, {"budget": -2.0})
        self.assertEqual(loaded_csv.steps[0].cost, 0.25)
        self.assertEqual(loaded_csv.steps[0].metadata, {"source_id": "paper-1"})
        engine.load_cartridge(loaded_json)
        self.assertEqual(len(engine.find_paths("a", "b")), 1)

    def test_cartridge_accepts_numeric_range_columns(self):
        cartridge = Cartridge.from_records(
            [
                {
                    "source": "feed",
                    "action": "convert",
                    "target": "product",
                    "pH_min": "6.5",
                    "pH_max": "7.5",
                }
            ]
        )

        self.assertEqual(cartridge.steps[0].constraints, {"pH": (6.5, 7.5)})

    def test_cartridge_from_dict_preserves_operator(self):
        cartridge = Cartridge.from_dict(
            {
                "name": "documents",
                "steps": [
                    {
                        "source": "claim",
                        "action": "limits",
                        "target": "scope",
                        "relation": "BLOCKS",
                    }
                ],
            }
        )

        self.assertEqual(cartridge.name, "documents")
        self.assertEqual(cartridge.steps[0].relation, "BLOCKS")

    def test_find_analogies_ranks_matching_topology(self):
        engine = UniversalEngine()
        chain = Cartridge.from_records(
            [
                Step("one", "a", "two"),
                Step("two", "b", "three"),
            ],
            name="chain",
        )
        branch = Cartridge.from_records(
            [
                Step("root", "a", "left"),
                Step("root", "b", "right"),
                Step("side", "c", "left"),
            ],
            name="branch",
        )
        engine.load_cartridge(chain)
        engine.load_cartridge(branch)

        query = [Step("x", "first", "y"), Step("y", "second", "z")]
        results = engine.find_analogies(query)

        self.assertEqual(results[0]["cartridge"], "chain")
        self.assertEqual(results[0]["similarity"], 1.0)
        self.assertGreater(results[0]["similarity"], results[1]["similarity"])

    def test_find_paths_sorts_by_total_cost_and_limits_top_k(self):
        engine = UniversalEngine(
            [
                Step("start", "expensive", "goal", cost=5.0),
                Step("start", "free", "goal", cost=0.0),
                Step("start", "moderate", "goal", cost=2.0),
            ]
        )

        paths = engine.find_paths("start", "goal")
        cheapest = engine.find_paths("start", "goal", top_k=2)

        self.assertEqual([path["total_cost"] for path in paths], [0.0, 2.0, 5.0])
        self.assertEqual([path["total_cost"] for path in cheapest], [0.0, 2.0])
        self.assertEqual(engine.find_paths("start", "goal", top_k=0), [])
        with self.assertRaises(ValueError):
            Step("start", "invalid cost", "goal", cost=-1.0)
        with self.assertRaises(ValueError):
            Step("start", "invalid cost", "goal", cost=float("inf"))

    def test_cartridge_embeddings_improve_analogy_differentiation(self):
        matching = Cartridge.from_records(
            [Step("urease", "hydrolysis", "ammonia")],
            name="matching",
        )
        unrelated = Cartridge.from_records(
            [Step("patent", "license invention", "claim")],
            name="unrelated",
        )
        engine = UniversalEngine()
        engine.load_cartridge(cartridge_with_embeddings(matching))
        engine.load_cartridge(cartridge_with_embeddings(unrelated))

        analogies = engine.find_analogies(
            [Step("urease", "hydrolysis", "ammonia")],
            gamma=0.0,
        )

        self.assertEqual(analogies[0]["cartridge"], "matching")
        self.assertGreater(
            analogies[0]["match_score"], analogies[1]["match_score"]
        )
        self.assertTrue(np.isfinite(hash_text_embedding("deterministic text")).all())
        custom_vector = np.array([1.0, 0.0])
        custom = cartridge_with_embeddings(
            Cartridge.from_records(
                [
                    Step(
                        "custom",
                        "embedding",
                        "step",
                        metadata={"embedding": custom_vector},
                    )
                ]
            )
        )
        np.testing.assert_array_equal(
            custom.steps[0].metadata["embedding"], custom_vector
        )

    def test_operator_phase_marks_opposition(self):
        self.assertEqual(
            compute_auto_phase(["GENERATES", "TRANSFORMS"]),
            0.0,
        )
        self.assertAlmostEqual(
            compute_auto_phase(["GENERATES", "DESTROYS"]),
            np.pi / 2,
        )
        self.assertEqual(compute_auto_phase(["DESTROYS"]), np.pi)

    def test_magnetic_spectrum_is_fixed_size_and_permutation_invariant(self):
        graph = nx.DiGraph()
        graph.add_edge("a", "b", relation="GENERATES")
        graph.add_edge("b", "c", relation="DESTROYS")
        permuted = nx.relabel_nodes(graph, {"a": "z", "b": "x", "c": "y"})

        spectrum = magnetic_laplacian_spectrum(graph, q=0.25, top_k=8)
        permuted_spectrum = magnetic_laplacian_spectrum(permuted, q=0.25, top_k=8)

        self.assertEqual(spectrum.shape, (8,))
        np.testing.assert_allclose(spectrum, permuted_spectrum)
        self.assertTrue(np.isfinite(spectrum).all())

    def test_interference_fallback_vectors_and_phase_contradiction(self):
        positive = nx.DiGraph()
        positive.add_edge("a", "b", relation="GENERATES")
        negative = nx.DiGraph()
        negative.add_edge("a", "b", relation="DESTROYS")

        aligned = valm_interference(
            None,
            positive,
            ["GENERATES"],
            None,
            positive,
            ["GENERATES"],
            gamma=0.0,
        )
        opposing = valm_interference(
            None,
            positive,
            ["GENERATES"],
            None,
            negative,
            ["DESTROYS"],
            gamma=0.0,
        )

        self.assertAlmostEqual(aligned, 1.0)
        self.assertAlmostEqual(opposing, -1.0)

    def test_interference_uses_provided_embeddings(self):
        graph = nx.DiGraph()
        graph.add_edge("a", "b", relation="GENERATES")

        interference = valm_interference(
            np.array([1.0, 0.0]),
            graph,
            ["GENERATES"],
            np.array([0.0, 1.0]),
            graph,
            ["GENERATES"],
            gamma=0.0,
        )

        self.assertAlmostEqual(interference, 0.0)

    def test_find_analogies_reports_operator_phase_contradictions(self):
        engine = UniversalEngine()
        engine.load_cartridge(
            Cartridge.from_records(
                [
                    Step("a", "one", "b", relation="DESTROYS"),
                    Step("b", "two", "c", relation="DESTROYS"),
                ],
                name="opposing-chain",
            )
        )

        analogies = engine.find_analogies(
            [
                Step("x", "one", "y", relation="GENERATES"),
                Step("y", "two", "z", relation="GENERATES"),
            ],
            gamma=0.0,
        )

        self.assertEqual(analogies[0]["cartridge"], "opposing-chain")
        self.assertTrue(analogies[0]["contradiction"])
        self.assertLess(analogies[0]["phase_cosine"], 0.0)
        self.assertLess(analogies[0]["interference"], 0.0)


if __name__ == "__main__":
    unittest.main()
