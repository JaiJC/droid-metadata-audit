# What is actually in DROID's language

## The question
DROID is the set generalist policies get trained and compared on, so before trusting a
language-conditioned number measured on it I wanted two things from the release itself.
How many distinct instructions does it really hold, and how much of the instruction is
already recoverable from gross motion summary with no language understanding at all.

## Their data
DROID 1.0.1 per-episode metadata, LeRobot port, meta/episodes/chunk-000/file-00*.parquet
at https://huggingface.co/datasets/lerobot/droid_1.0.1. Paper: Khazatsky et al., DROID:
A Large-Scale In-the-Wild Robot Manipulation Dataset, arXiv:2403.12945. I pulled the
seven metadata files with column selection, so no video is downloaded and the whole
thing is about ten megabytes.

Reproduced: 78,864 episodes marked successful, against the 76,000 trajectories quoted
for the dataset. That is 3.8 percent high, which I read as the public 1.0.1 cut being
slightly larger than the one the paper counted, not as a disagreement. Total 95,658
episodes and 27,630,375 frames, which at 15 Hz is 511.7 hours.

## What I did
Normalised every instruction to lower case without punctuation, then counted distinct
strings, strings used exactly once, and the share of annotated episodes covered by the
hundred most repeated instructions. Collapsed each instruction to a skeleton by dropping
articles, prepositions and direction words, to see how much of the diversity is
boilerplate. Then took the fifty most repeated instructions, sampled 57 episodes of each
so chance is exactly 2 percent, and asked a gradient boosted tree to name the
instruction from episode-level motion statistics alone: mean and spread of cartesian
velocity, mean gripper position, and episode length.

## How to run
```
python3 script.py
```
With `cache/droid_episode_meta.parquet` present it runs offline in about eight seconds.
Delete the cache and it pulls the seven metadata files itself.

## Honest limits
These are per-episode summary statistics, not trajectories, so the classifier result is
a statement about coarse motion signatures and not about what a policy would learn from
frames. The 22 percent figure counts episodes whose language field is empty in this
port; some of those may have annotations elsewhere in the original release, which I did
not check. Instruction counting by normalised string is crude: it treats "put the marker
in the cup" and "put the marker in the mug" as different tasks, which for some purposes
they are and for others they are not, and the skeleton collapse is a rough way of
bracketing that. The success flag is the dataset's own, not my judgement of success.
