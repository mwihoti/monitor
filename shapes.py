"""Notice somebody the pose model can't make out: an arm reaching into the picture, or a person so
close to the camera that they are only a dark shape.

The camera stands still, so the empty room can be learned. Whatever covers a good part of it and
moves is somebody. Light alone doesn't count: when a lamp or a screen brightens the wall, the
tiles and edges on it are still there, while a person hides them. Every part of the picture has its own limit, learned from how much it changes when
the room is empty, so a television or a flickering lamp isn't taken for a person.
"""
