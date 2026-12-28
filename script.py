"""What is actually in DROID's language, and how much of it a policy can get from motion alone.

Question: DROID is the set generalist policies are trained and compared on. Before
trusting a language-conditioned number measured on it, I wanted to know two things from
the release itself. How many distinct instructions does it really contain, and how much
of the instruction is already recoverable from gross motion summary with no language
understanding at all.

Data: DROID 1.0.1 per-episode metadata, from the LeRobot port at
huggingface.co/datasets/lerobot/droid_1.0.1 (meta/episodes/chunk-000/file-00*.parquet).
95,658 episodes, their language annotations, lengths, success flags and per-episode
action statistics. No video is downloaded. The paper is Khazatsky et al., DROID: A
Large-Scale In-the-Wild Robot Manipulation Dataset, arXiv:2403.12945.

Reproduced: the count of successful episodes, against the 76k trajectories quoted for
the dataset.

Extension: the language itself, and a 50-way instruction classifier that sees only
episode-level motion statistics.

Run: python3 script.py   (uses cache/droid_episode_meta.parquet, about 20 seconds)
"""

import pathlib
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

HERE = pathlib.Path(__file__).parent
CACHE = HERE / "cache" / "droid_episode_meta.parquet"
REMOTE = ("https://huggingface.co/datasets/lerobot/droid_1.0.1/resolve/main/"
          "meta/episodes/chunk-000/file-%03d.parquet")
COLUMNS = ["episode_index", "tasks", "length", "stats/is_episode_successful/mean",
           "stats/action.cartesian_velocity/mean", "stats/action.cartesian_velocity/std",
           "stats/action.gripper_position/mean"]
FPS = 15
TOP = 50                      # instructions in the classification test
PER_CLASS = 57                # the smallest of those instruction counts
STOP = set("the a an to of on in into from at left right side front back top bottom "
           "up down and then its it".split())


def load():
    """Read the cached metadata, or pull the seven metadata files and cache them."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    frames = [pd.read_parquet(REMOTE % i, columns=COLUMNS) for i in range(7)]
    df = pd.concat(frames, ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE)
    return df


def normalise(text):
    """Lower case, strip punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def features(df):
    """Episode level motion summary: velocity mean and spread, gripper, duration."""
    parts = [np.stack(df[c].apply(np.asarray)) for c in COLUMNS[4:]]
    return np.hstack(parts + [df["length"].to_numpy(float)[:, None]])


def main():
    df = load()
    df["succ"] = df["stats/is_episode_successful/mean"].apply(
        lambda v: float(np.asarray(v).ravel()[0]))
    df["inst"] = df["tasks"].apply(lambda r: normalise(r[0]) if len(r) else "")
    frames, hours = int(df["length"].sum()), df["length"].sum() / FPS / 3600
    good = int((df["succ"] > 0.5).sum())
    lines = [f"episodes {len(df)}  frames {frames}  hours_at_15hz {hours:.1f}",
             f"successful_episodes {good}  success_rate {df['succ'].mean():.3f}  "
             f"reported_in_paper 76000  difference_pct "
             f"{100 * (good - 76000) / 76000:+.1f}"]

    blank = int((df["inst"] == "").sum())
    ann = df[df["inst"] != ""].copy()
    counts = ann["inst"].value_counts()
    ann["skel"] = ann["inst"].apply(
        lambda s: " ".join(w for w in s.split() if w not in STOP))
    lines += [f"episodes_with_no_instruction {blank} ({100 * blank / len(df):.1f} pct)",
              f"annotated_episodes {len(ann)}  distinct_instructions {counts.size}  "
              f"distinct_skeletons {ann['skel'].nunique()}",
              f"instructions_used_once {int((counts == 1).sum())} "
              f"({100 * (counts == 1).sum() / counts.size:.1f} pct of distinct, "
              f"{100 * (counts == 1).sum() / len(ann):.1f} pct of annotated episodes)",
              f"top100_instruction_share_of_annotated "
              f"{100 * counts.to_numpy()[:100].sum() / len(ann):.1f} pct"]

    top = list(counts.index[:TOP])
    balanced = pd.concat([ann[ann["inst"] == t].sample(PER_CLASS, random_state=0)
                          for t in top], ignore_index=True)
    X, y = features(balanced), balanced["inst"].to_numpy()
    x_tr, x_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0,
                                              stratify=y)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x_tr, y_tr)
    acc = float((model.predict(x_te) == y_te).mean())
    lines.append(f"instruction_from_motion_only top{TOP} balanced accuracy {acc:.3f}  "
                 f"chance {1 / TOP:.3f}  ratio {acc * TOP:.1f}x  "
                 f"episodes_per_instruction {PER_CLASS}")

    head = (f"HEADLINE: DROID 1.0.1 holds {len(df)} episodes and {hours:.0f} hours, of "
            f"which {good} are marked successful against the 76,000 quoted, but "
            f"{blank} episodes ({100 * blank / len(df):.0f} percent) carry no "
            f"instruction at all, {int((counts == 1).sum())} of the {counts.size} "
            f"distinct instructions appear exactly once, and a classifier given only "
            f"episode level motion statistics names which of the 50 most repeated "
            f"instructions an episode belongs to {acc:.2f} of the time against "
            f"{1 / TOP:.2f} chance.")
    (HERE / "result.txt").write_text(head + "\n\n" + "\n".join(lines) + "\n")
    print(head)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
