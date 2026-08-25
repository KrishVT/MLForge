"""
hangman.py — Interactive Human-Playable Hangman
================================================

A terminal-based Hangman game where the human player guesses a randomly
selected word from a corpus file. Features:

  - Configurable mistake threshold
  - Visual mistake progress bar
  - Multi-character guess support
  - Replay loop

Usage
-----
  python hangman.py

Requires a `base` file in the same directory containing one word per line.

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import random


def play_hangman(words, err_max=6):
    """
    Run a single round of Hangman.

    Parameters
    ----------
    words : list of str
        Word corpus to sample from.
    err_max : int
        Maximum incorrect guesses before the game is lost.

    Returns
    -------
    bool
        True if the player won, False otherwise.
    """
    secret = words[random.randint(0, len(words) - 1)]

    # Initialize the reveal mask with underscores
    reveal = ["_"] * len(secret)
    err_count = 0
    guess_count = 0

    while err_count < err_max and "_" in reveal:
        # Display current game state
        print(f"\n\n\nHere is your word:  {' '.join(reveal)}")
        bar = "█" * err_count + " " * (err_max - err_count)
        print(f"Mistake bar: │{bar}│ ({err_count}/{err_max})")

        # Get and validate the player's guess
        usr_in = input("Enter your character guess(es): ")
        while True:
            try:
                guess = str(usr_in).lower()
                if not guess.isalpha():
                    usr_in = input("Invalid input — try again: ")
                    continue
            except ValueError:
                usr_in = input("Invalid input — try again: ")
                continue
            break

        guess_count += len(guess)

        # Check each guessed character against the secret word
        for c in guess:
            error = True
            for i in range(len(secret)):
                if secret[i] == c:
                    reveal[i] = c
                    error = False
            if error:
                err_count += 1

    # Display result
    if err_count >= err_max:
        bar = "█" * err_count + " " * (err_max - err_count)
        print(f"\n\n\nMistake bar: │{bar}│ ({err_count}/{err_max})")
        print(f'Sorry! You have reached the mistake threshold.')
        print(f'The word was: "{secret}"')
        return False
    else:
        print(f'\n\n\nGreat — you correctly guessed the word: "{secret}"')
        print(f"You took {guess_count} guesses and made {err_count} mistakes.")
        return True


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Get mistake threshold from user
    usr_in = input("Enter the maximum number of mistakes (blank → 6): ")
    while True:
        if len(usr_in) == 0:
            err_max = 6
        else:
            try:
                err_max = int(usr_in)
            except ValueError:
                usr_in = input("Invalid input — try again (blank → 6): ")
                continue
        break

    # Load word corpus
    with open("base", "r") as f:
        words = f.read().split("\n")[:-1]

    # Game loop
    while True:
        play_hangman(words, err_max)
        usr_in = input("\n\n\nEnter 'Y' or 'y' to play again: ")
        if str(usr_in).lower() != "y":
            break
