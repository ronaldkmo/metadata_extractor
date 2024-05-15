class FeatExtractor:
    def __init__(self, result_path, hop_size, win_length, fig_width, fig_height):
        self.y = None
        self.sr = None
        self.result_path = result_path
        self.fig_width = fig_width
        self.fig_height = fig_height
        self.hop_size = hop_size
        self.win_length = win_length

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, value):
        self._y = value

    @property
    def sr(self):
        return self._sr

    @sr.setter
    def sr(self, value):
        self._sr = value
