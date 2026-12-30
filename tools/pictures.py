"""OpenCV on Windows cannot open or save a picture when a folder has an accent or another alphabet in its name, such as
C:/Users/José. Python can. So for those folders Python reads and writes the file, and OpenCV only packs and unpacks it.
Every tool that reads or writes pictures imports this one after cv2."""
import os

import cv2
import numpy as np

if not hasattr(cv2, "izanagi_read"):
    cv2.izanagi_read, cv2.izanagi_write = cv2.imread, cv2.imwrite

    def imread(path, flags=cv2.IMREAD_COLOR):
        path = os.fspath(path)
        if path.isascii():
            return cv2.izanagi_read(path, flags)
        try:
            data = np.fromfile(path, np.uint8)
        except OSError:
            return None
        return cv2.imdecode(data, flags) if len(data) else None

    def imwrite(path, image, params=()):
        path = os.fspath(path)
        if path.isascii():
            return cv2.izanagi_write(path, image, list(params))
        good, data = cv2.imencode(os.path.splitext(path)[1], image, list(params))
        if good:
            data.tofile(path)
        return good

    cv2.imread, cv2.imwrite = imread, imwrite
