"""Picks which side of the picture is 'the figure' when there aren't enough pieces for both."""


class Figure:
    def __init__(self):
        self.dark = True

    def __call__(self, mask):
        share = mask.mean()
        if share > .6:
            self.dark = False
        elif share < .4:
            self.dark = True
        return mask if self.dark else ~mask
