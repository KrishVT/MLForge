"""
hangman_bot.py — Merlin: The Game Host
=======================================

Merlin manages the Hangman game state. It:
  - Holds the secret word and the character-reveal mask.
  - Processes guesses from Arthur (the AI player).
  - Tracks per-round and cumulative error counts.
  - Enforces the mistake threshold.
  - Reports win/loss statistics after batch evaluation.

The name "Merlin" follows the challenge–response metaphor used in
interactive proof systems (Arthur–Merlin protocols).

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""


class Merlin:
    """
    Game host that manages Hangman rounds for the AI player.

    Parameters
    ----------
    err_max : int
        Maximum number of incorrect guesses allowed per round.
    """

    def __init__(self, err_max):
        self.secret = ""          # Current secret word
        self.reveal = ""          # Current character-reveal mask
        self.err_max = err_max    # Max mistakes allowed per round
        self.tot_err_count = 0    # Cumulative errors across all rounds
        self.rnd_err_count = 0    # Errors in the current round
        self.fail_count = 0       # Total rounds lost
        self.fail_list = []       # Words that were not guessed
        self.win_list = []        # Words that were correctly guessed
        self.arthur = None        # Reference to the AI player

    def meet(self, arthur):
        """Register the AI player (Arthur) for communication."""
        self.arthur = arthur

    def reset(self, secret):
        """
        Initialize a new round with the given secret word.
        Resets the reveal mask to all underscores and clears the round error count.
        """
        self.secret = secret
        self.reveal = ["_"] * len(secret)
        self.rnd_err_count = 0

    def msg(self, guess, done=False):
        """
        Process a guess from Arthur.

        Parameters
        ----------
        guess : str
            One or more characters guessed by Arthur.
            A guess of '0' signals that Arthur is giving up.
        done : bool
            If True, Arthur is making its final guess and will not send more.

        Outcomes
        --------
        - If the guess exceeds the error threshold → round lost.
        - If all characters are revealed → round won.
        - If Arthur signals done but word is incomplete → round lost.
        - Otherwise → send the updated mask back to Arthur.
        """
        # Arthur gives up (should ideally never happen)
        if guess == "0":
            print(f"Warning: Arthur has given up on the word '{self.secret}'")
            self.tot_err_count += self.rnd_err_count
            self.fail_count += 1
            return

        # Process each guessed character
        for c in guess:
            error = True
            for i in range(len(self.secret)):
                if self.secret[i] == c:
                    self.reveal[i] = c
                    error = False

            if error:
                self.rnd_err_count += 1

        # Check for loss (too many mistakes)
        if self.rnd_err_count >= self.err_max:
            self.fail_count += 1
            self.fail_list.append(self.secret)
            self.tot_err_count += self.rnd_err_count
            return

        # Check for win (all characters revealed)
        if "_" not in self.reveal:
            self.win_list.append(self.secret)
            self.tot_err_count += self.rnd_err_count
            return

        # Arthur is done but the word is still incomplete
        if done:
            self.fail_count += 1
            self.fail_list.append(self.secret)
            self.tot_err_count += self.rnd_err_count
            return

        # Continue playing: send updated mask to Arthur
        self.arthur.msg(" ".join(self.reveal))

    def reset_and_play(self, secret):
        """Initialize a new round and send the initial mask to Arthur."""
        self.reset(secret)
        self.arthur.msg(" ".join(self.reveal))
