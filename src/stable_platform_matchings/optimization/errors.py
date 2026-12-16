"""Exceptions shared by the optimizer and the search strategies."""


class SearchTimeLimit(Exception):
    """Raised inside an interruptible primal or dual solve once the search time limit is reached.

    The search strategies catch it around node solves that may be abandoned, record
    `termination = "time_limit"`, and stop the search.
    """
