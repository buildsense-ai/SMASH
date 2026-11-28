"""Run the UNMODIFIED answer.py logic with another base-model family (FAILURE-MODES-ICML-P0P1.md 2.1).
Only the model id is rebound; prompt, max_tokens, JSON mode and parser are answer.py's own.
usage: python answer_family.py <model> <system> <qid>
"""
import functools
import sys

import answer
import common

answer.BASE_MODEL = sys.argv[1]
answer.chat = functools.partial(common.chat, model=sys.argv[1])
answer.run(sys.argv[2], sys.argv[3])
