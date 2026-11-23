"""Build and test the verified learned-review candidate through the normal offline CLI."""

from build_learned_review_candidate import build
import position_balanced_release_trial


if __name__ == "__main__":
    position_balanced_release_trial.build = build
    position_balanced_release_trial.main()
