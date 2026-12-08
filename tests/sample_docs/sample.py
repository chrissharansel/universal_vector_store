import math


def area(r):
    """Circle area."""
    return math.pi * r * r


class Shape:
    def __init__(self, name):
        self.name = name
