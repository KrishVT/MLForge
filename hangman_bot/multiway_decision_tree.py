"""
multiway_decision_tree.py — Generic Multiway Decision Tree Framework
=====================================================================

A reusable, pluggable decision tree supporting:
  - Arbitrary multiway splits (not restricted to binary)
  - Configurable maximum depth and minimum leaf size
  - Pluggable split actors (decide how to partition data at internal nodes)
  - Pluggable leaf actors (make predictions at leaves)
  - Ancestor-path tracking (each node knows its full split history)
  - Tree-structured console visualization during training

Architecture
------------
  Node: Recursive building block. Each node is either:
    - Internal: holds a split actor + dictionary of children keyed by outcome
    - Leaf:     holds a leaf actor that makes final predictions

  Tree: Top-level wrapper managing training and prediction entry points.

The split and leaf actors are injected via callback functions during training,
making the framework agnostic to the specific learning algorithm (e.g., ID3,
CART, or custom strategies).

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import numpy as np
import warnings


class Node:
    """
    A single node in the multiway decision tree.

    Attributes
    ----------
    depth : int
        Depth of this node (root = 0).
    parent : Node or None
        Reference to the parent node.
    actor : object
        A split actor (internal node) or leaf actor (leaf node).
    children : dict
        Maps outcome → child Node for internal nodes.
    is_leaf : bool
        True if this node makes final predictions.
    ancestor_splits : list of [attr, outcome]
        Full split path from root to this node.
    size : int
        Number of training points that reached this node.
    """

    def __init__(self, depth, parent, size):
        self.depth = depth
        self.actor = None
        self.parent = parent
        self.children = {}
        self.is_leaf = True
        self.ancestor_splits = []
        self.size = size

    def train(self, trn_pts, get_split_actor, get_leaf_actor,
              min_leaf_size, max_depth, is_pure_enough, get_size,
              fmt_str, verbose):
        """
        Recursively train this node and its subtree.

        Parameters
        ----------
        trn_pts : object
            Training data reaching this node (format depends on the application).
        get_split_actor : callable
            (trn_pts, ancestors) → (split_actor, split_dict)
            split_dict maps outcome → subset of trn_pts.
        get_leaf_actor : callable
            (trn_pts, ancestors) → leaf_actor
        min_leaf_size : int
            Minimum number of data points to allow a split.
        max_depth : int
            Maximum tree depth.
        is_pure_enough : callable
            (trn_pts) → bool. Returns True if data is homogeneous enough to stop.
        get_size : callable
            (trn_pts) → int. Returns the number of data points.
        fmt_str : str
            Prefix string for tree visualization.
        verbose : bool
            Whether to print the tree structure.
        """
        # --- Stopping conditions: make this a leaf ---
        if self.size <= min_leaf_size or self.depth >= max_depth or is_pure_enough(trn_pts):
            self.is_leaf = True
            self.actor = get_leaf_actor(trn_pts, self.ancestor_splits)
            if verbose:
                print("█")  # Leaf marker
            return

        # --- This node will split ---
        self.is_leaf = False

        # Get the best split and the resulting partitions
        (self.actor, split_dict) = get_split_actor(trn_pts, self.ancestor_splits)
        split_attr = self.actor.get_attr()

        if verbose:
            print(split_attr)

        # Create and recursively train a child for each outcome
        for (i, (outcome, trn_split)) in enumerate(split_dict.items()):
            is_last = (i == len(split_dict) - 1)

            if verbose:
                connector = "└───" if is_last else "├───"
                print(fmt_str + connector, end="")

            next_fmt_str = fmt_str + ("    " if is_last else "│   ")

            child = Node(depth=self.depth + 1, parent=self, size=get_size(trn_split))
            child.ancestor_splits = self.ancestor_splits.copy()
            child.ancestor_splits.append([split_attr, outcome])

            self.children[outcome] = child
            child.train(trn_split, get_split_actor, get_leaf_actor,
                        min_leaf_size, max_depth, is_pure_enough,
                        get_size, next_fmt_str, verbose)

    def predict(self, tst_pts):
        """
        Predict labels for test points by routing them through the tree.

        For internal nodes, the split actor partitions test points among children.
        For leaf nodes, the leaf actor makes predictions directly.

        Returns
        -------
        list
            Ordered predictions for each test point.
        """
        if self.is_leaf:
            return self.actor.predict(tst_pts, self.ancestor_splits)

        # Route test points to the appropriate children
        split_dict = self.actor.split(tst_pts, self.ancestor_splits)

        pred = []
        indices = []

        for (outcome, (idx, tst_split)) in split_dict.items():
            if outcome not in self.children:
                # Unseen outcome during test — use fallback prediction
                warnings.warn(
                    f"Unseen outcome '{outcome}' — using default_predict",
                    UserWarning
                )
                child_pred = self.actor.default_predict(tst_split, self.ancestor_splits)
            else:
                child_pred = self.children[outcome].predict(tst_split)

            pred += child_pred
            indices += idx

        # Restore original ordering of predictions
        idx_sort = np.argsort(indices)
        return [pred[idx_sort[i]] for i in range(len(indices))]


class Tree:
    """
    Top-level multiway decision tree.

    Parameters
    ----------
    min_leaf_size : int
        Minimum data points required to split a node.
    max_depth : int
        Maximum depth of the tree.
    """

    def __init__(self, min_leaf_size=1, max_depth=6):
        self.min_leaf_size = min_leaf_size
        self.max_depth = max_depth
        self.root = None

    def train(self, trn_pts, get_split_actor, get_leaf_actor,
              is_pure_enough, get_size, verbose=False):
        """Train the tree from scratch."""
        self.root = Node(depth=0, parent=None, size=get_size(trn_pts))

        if verbose:
            print("root")
            print("└───", end="")

        self.root.train(
            trn_pts, get_split_actor, get_leaf_actor,
            self.min_leaf_size, self.max_depth,
            is_pure_enough, get_size, "    ", verbose
        )

    def predict(self, tst_pts):
        """Predict labels for test data."""
        return self.root.predict(tst_pts)
