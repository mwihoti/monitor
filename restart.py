"""Restart the camera over the network.

Small cameras sometimes stop sending video while the rest of them still works: they answer a ping, and
their ONVIF service, which other programs use to control them, still listens. That service can restart
the camera, which brings the video back without anybody having to pull the plug.

Only two things are ever asked of the camera: what time it thinks it is, because a password is only
valid together with the time, and to restart. Its settings are not touched.
"""
import base64
import datetime
import hashlib
import logging
import os
import re
import time
import urllib.error
