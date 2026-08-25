"""
train_id3.py — ID3 Decision Tree Training for Hangman
=====================================================

Trains a multiway decision tree on an English word corpus using the ID3
algorithm (information gain via Shannon entropy) over character-reveal masks.

Split Strategy
--------------
  - Root node: splits words by length (groups identical-length words together).
  - Subsequent nodes: selects the character c (from unused characters) that
    minimizes the entropy of the resulting mask partition. Each outcome is
    a character-reveal mask (e.g., "_ a _ _ e" for the word "apple" when
    characters {a, e} have been guessed).

The trained tree is serialized to `dt.mdl` via pickle for use by the AI
player (Arthur / id3_bot.py).

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import pickle
import numpy as np
from string import ascii_lowercase
import multiway_decision_tree as mdt


# ═══════════════════════════════════════════════════════════════════════
# SPLIT / LEAF ACTOR CLASSES
# ═══════════════════════════════════════════════════════════════════════

class SplitActor:
    """
    Stores the character chosen for splitting at an internal node.
    At the root, attr="len" (split by word length).
    At other nodes, attr is a single character like 'e', 'a', etc.
    """

    def __init__(self, attr, outcomes=None):
        self.attr = attr

    def get_attr(self):
        return self.attr


class LeafActor:
    """
    Stores the word(s) at a leaf node.
    When Arthur reaches a leaf, it uses these words to make its final guess.
    """

    def __init__(self, data):
        self.data = data


# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def get_size(trn_pts):
    """Return the number of words in the training set."""
    return len(trn_pts)


def is_pure_enough(trn_pts):
    """A set with 0 or 1 words cannot be split further."""
    return len(trn_pts) < 2


def get_leaf_actor(trn_pts, ancestors):
    """Create a leaf actor storing the remaining word(s)."""
    return LeafActor(data=trn_pts)


def get_entropy(counts):
    """
    Compute Shannon entropy of a distribution given element counts.

    H = Σ (n_i / N) · log₂(n_i)

    This formulation is used for computing information gain during
    character selection. Elements with zero counts are excluded.

    Parameters
    ----------
    counts : ndarray of positive ints
        Number of words in each partition.

    Returns
    -------
    float
        Entropy value.
    """
    assert np.min(counts) > 0, "Elements with zero or negative counts detected"

    num_elements = counts.sum()
    if num_elements <= 1:
        return 0

    proportions = counts / num_elements
    return np.sum(proportions * np.log2(counts))


def get_mask(char_list, word):
    """
    Generate a character-reveal mask for a word given the guessed characters.

    Example: get_mask(['a', 'e'], 'apple') → 'a _ _ _ e'

    Parameters
    ----------
    char_list : list of str
        Characters guessed so far.
    word : str
        The target word.

    Returns
    -------
    str
        Space-separated mask with '_' for unrevealed characters.
    """
    mask = []
    for c in word:
        mask.append(c if c in char_list else "_")
    return " ".join(mask)


def try_attr(char_list, words):
    """
    Evaluate a character set by computing the entropy of the resulting
    mask partition over the word list.

    Returns
    -------
    entropy : float
        Shannon entropy of the partition.
    split_dict : dict
        Maps each mask string → list of words producing that mask.
    """
    split_dict = {}
    count_dict = {}

    for word in words:
        mask = get_mask(char_list, word)
        if mask not in split_dict:
            split_dict[mask] = []
            count_dict[mask] = 0
        split_dict[mask].append(word)
        count_dict[mask] += 1

    entropy = get_entropy(np.array(list(count_dict.values())))
    return entropy, split_dict


def get_split_actor(trn_pts, ancestors):
    """
    ID3 split selection: find the character that minimizes entropy.

    At the root node (no ancestors), the split is by word length.
    At subsequent nodes, we iterate over all unused lowercase characters
    and pick the one whose character-reveal mask partition has minimum entropy.

    Parameters
    ----------
    trn_pts : list of str
        Words reaching this node.
    ancestors : list of [attr, outcome]
        Split history from root to this node.

    Returns
    -------
    split_actor : SplitActor
    split_dict  : dict mapping mask → list of words
    """
    # Root node: split purely by word length
    if len(ancestors) == 0:
        (entropy, split_dict) = try_attr([], trn_pts)
        return (SplitActor("len"), split_dict)

    # Extract previously guessed characters (skip the root "len" split)
    ancestor_attr = [split[0] for split in ancestors][1:]

    best_entropy = np.inf
    best_attr = ""
    best_split_dict = None

    # Try each unused character and pick the one with minimum entropy
    for c in [ch for ch in ascii_lowercase if ch not in ancestor_attr]:
        char_list = ancestor_attr.copy()
        char_list.append(c)
        (entropy, split_dict) = try_attr(char_list, trn_pts)

        if entropy < best_entropy:
            best_entropy = entropy
            best_attr = c
            best_split_dict = split_dict

    return (SplitActor(best_attr), best_split_dict)


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Load the word corpus (one word per line)
    with open("base", "r") as f:
        words = f.read().split("\n")[:-1]  # Drop trailing empty line

    print(f"Loaded {len(words)} words from corpus.")

    # Train the ID3 decision tree
    MAX_DEPTH = 25
    dt = mdt.Tree(min_leaf_size=1, max_depth=MAX_DEPTH)

    print(f"Training ID3 tree (max_depth={MAX_DEPTH})...\n")
    dt.train(words, get_split_actor, get_leaf_actor,
             is_pure_enough, get_size, verbose=True)

    # Serialize the trained tree for use by the AI player (id3_bot.py)
    with open("dt.mdl", "wb") as f:
        pickle.dump(dt, f)

    print(f"\nTree serialized to dt.mdl")
