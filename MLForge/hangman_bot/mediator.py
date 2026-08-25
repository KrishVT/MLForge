"""
mediator.py — Batch Evaluation Orchestrator
============================================

Orchestrates a full batch evaluation of Arthur (AI player) vs. Merlin
(game host) across the entire word corpus. Reports:

  - Total words tested
  - Number of losses
  - Total and average errors per word
  - Optional win/loss word lists

Includes a real-time color-coded progress bar using colorama.

Usage
-----
  1. First train the decision tree:  python train_id3.py
  2. Then run evaluation:            python mediator.py

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import time
import colorama
from id3_bot import Arthur
from hangman_bot import Merlin

# Enable ANSI color codes on Windows terminals
colorama.init(convert=True)


def run_evaluation(word_file="base", err_max=6):
    """
    Run Arthur vs. Merlin on every word in the corpus.

    Parameters
    ----------
    word_file : str
        Path to the word list file (one word per line).
    err_max : int
        Maximum mistakes allowed per round.
    """
    # --- Load word corpus ---
    with open(word_file, "r") as f:
        words = f.read().split("\n")[:-1]
    num_words = len(words)

    # --- Initialize players ---
    merlin = Merlin(err_max)
    arthur = Arthur()
    merlin.meet(arthur)
    arthur.meet(merlin)

    # --- Run all games with a progress bar ---
    print(f"Evaluating Arthur on {num_words} words (max {err_max} mistakes)...\n")

    for i, secret in enumerate(words):
        arthur.reset()
        merlin.reset_and_play(secret)

        # --- Color-coded progress bar ---
        completion = round(i * 75 / num_words)
        padding = (20 - len(secret)) * " "

        if completion < 25:
            color = colorama.Fore.LIGHTRED_EX
        elif completion < 50:
            color = colorama.Fore.LIGHTYELLOW_EX
        else:
            color = colorama.Fore.LIGHTGREEN_EX

        bar = "█" * completion + "." * (75 - completion)
        print(f"{color}\r│{bar}│ ({i + 1}/{num_words}) {secret}{padding}",
              end="", flush=True)

        # Brief sleep every 20 words to allow terminal to render
        if i % 20 == 0:
            time.sleep(1e-3)

    # --- Print final statistics ---
    print(colorama.Fore.RESET)
    avg_errors = merlin.tot_err_count / num_words
    print(f"\n{num_words} words, {merlin.fail_count} losses, "
          f"and total {merlin.tot_err_count} errors "
          f"(avg {avg_errors:.4f} errors per word)")

    # --- Optional: show win/loss word lists ---
    usr_in = input("\nPress 'w' for win list, 'l' for loss list, "
                   "'wl' for both, or any other key for neither: ")
    if "w" in usr_in:
        print(f"\n\nSuccess cases: {merlin.win_list}")
    if "l" in usr_in:
        print(f"\n\nFailure cases: {merlin.fail_list}")


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Get mistake threshold from user (default: 6)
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

    run_evaluation(err_max=err_max)
