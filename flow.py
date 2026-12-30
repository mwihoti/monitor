"""Where everything in the picture is heading, as arrows.

Between two pictures, every small patch is looked up again nearby (dense optical flow). The picture is
divided into cells, and a cell where enough has moved gets one arrow with the typical direction and
speed. It works on anything that moves: hands, a chair that rolls, a curtain in the wind.
"""
