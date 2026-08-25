"""
id3_bot.py — Arthur: The AI Hangman Player
===========================================

Arthur uses a pre-trained ID3 decision tree (serialized in `dt.mdl`) to
play Hangman. It traverses the tree based on character-reveal masks received
from Merlin (the game host).

Decision Logic
--------------
  1. Start at the root of the decision tree.
  2. At each internal node, send the node's character query to Merlin.
  3. Merlin responds with an updated mask (e.g., "_ a _ _ e").
  4. Use the mask as the key to descend to the appropriate child node.
  5. At a leaf node, guess all remaining un-guessed characters in one shot.

The tree was trained using ID3 (entropy minimization) over character-reveal
masks on the full word corpus, so Arthur's guessing strategy is globally
optimized for minimum expected errors.

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import pickle


class Arthur:
    """
    AI Hangman player that navigates a pre-trained ID3 decision tree.

    The tree is loaded from `dt.mdl` at initialization. During a game,
    Arthur receives character-reveal masks from Merlin and descends the
    tree accordingly.
    """

    def __init__(self):
        # Load the serialized decision tree
        with open("dt.mdl", "rb") as f:
            self.dt = pickle.load(f)

        self.node_to_ask = self.dt.root  # Current position in the tree
        self.merlin = None               # Reference to the game host
        self.is_done = False             # Whether this round is finished

    def meet(self, merlin):
        """Register the game host (Merlin) for communication."""
        self.merlin = merlin

    def reset(self):
        """Reset state for a new round (return to tree root)."""
        self.node_to_ask = self.dt.root
        self.is_done = False

    def msg(self, mask):
        """
        Process a character-reveal mask from Merlin and respond.

        Parameters
        ----------
        mask : str
            Space-separated reveal mask, e.g., "_ a _ _ e".
            Used as the key to navigate the decision tree.
        """
        if self.node_to_ask.is_leaf:
            # --- At a leaf node: make final guess ---

            if self.is_done:
                # Already finished this round but Merlin is still asking
                # This shouldn't happen — give up as a safety measure
                print("Warning: Arthur is already done!")
                self.merlin.msg("0")
                return

            # Collect all previously guessed characters from the tree path
            ancestor_attr = [split[0] for split in self.node_to_ask.ancestor_splits][1:]

            # The leaf stores the predicted word
            word = self.node_to_ask.actor.data[0]

            # Guess all characters in the word that haven't been guessed yet
            guess = []
            for c in word:
                if c not in ancestor_attr:
                    guess.append(c)

            self.is_done = True
            self.merlin.msg("".join(guess), done=True)

        else:
            # --- At an internal node: descend based on the mask ---
            self.node_to_ask = self.node_to_ask.children[mask]

            if self.node_to_ask.is_leaf:
                # Leaf nodes don't ask questions — predict immediately
                self.msg(mask)
            else:
                # Send the character query to Merlin
                self.merlin.msg(self.node_to_ask.actor.attr)
