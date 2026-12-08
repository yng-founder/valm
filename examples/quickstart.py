"""Minimal end-to-end example of valm: constrained routing and structural analogies."""

from valm import Cartridge, Step, UniversalEngine, cartridge_with_embeddings


def main() -> None:
    # 1. Define a small process graph (e.g., thermal & chemical stage management)
    bioprocess = Cartridge.from_records(
        [
            Step(
                source="raw_slurry",
                action="acid_pretreatment",
                target="conditioned_feed",
                relation="TRANSFORMS",
                constraints={"pH": (5.5, 7.5), "temp": (20.0, 40.0)},
                effects={"pH": -1.5},  # Lowers pH by 1.5 for the next step
                cost=1.0,
            ),
            Step(
                source="conditioned_feed",
                action="alkaline_biofilter",
                target="clean_output",
                relation="BLOCKS",
                constraints={"pH": (6.5, 8.0), "temp": (25.0, 35.0)},  # Will fail after -1.5 pH shift!
                cost=1.5,
            ),
            Step(
                source="conditioned_feed",
                action="acid_tolerant_biofilter",
                target="clean_output",
                relation="BLOCKS",
                constraints={"pH": (4.0, 6.5), "temp": (25.0, 35.0)},  # Compatible after pH shift
                cost=2.2,
            ),
        ],
        name="bioprocess",
    )

    # 2. Load a second domain to test cross-domain structural analogies
    acoustics = Cartridge.from_records(
        [
            Step(
                source="noise_signal",
                action="phase_inversion",
                target="quiet_zone",
                relation="BLOCKS",
            )
        ],
        name="acoustics",
    )

    engine = UniversalEngine()
    engine.load_cartridge(cartridge_with_embeddings(bioprocess))
    engine.load_cartridge(cartridge_with_embeddings(acoustics))

    # 3. Find feasible paths (automatically rejects incompatible pH shift)
    print("=== Feasible Process Paths ===")
    paths = engine.find_paths("raw_slurry", "clean_output")
    for path in paths:
        chain = " -> ".join(step.action for step in path["steps"])
        print(f"Path: {chain}")
        print(f"  Total cost : {path['total_cost']}")
        print(f"  Safe window: {path['constraints']}")
        print(f"  Net effects: {path['effects']}\n")

    # 4. Find cross-domain structural analogies
    print("=== Cross-Domain Analogies ===")
    query = [Step("toxic_gas", "active_neutralization", "safe_air", relation="BLOCKS")]
    for match in engine.find_analogies(query):
        print(
            f"Domain: {match['cartridge']:12s} | "
            f"Score: {match['match_score']:.3f} | "
            f"Contradiction: {match['contradiction']}"
        )


if __name__ == "__main__":
    main()