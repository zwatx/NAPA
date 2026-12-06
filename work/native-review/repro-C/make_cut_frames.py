"""Review repro (part C): frames with a tag whose border runs off the frame edge (from tests/test_napa_detector.py)."""

import cv2
import numpy as np

D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def pgm(path, img):
    h, w = img.shape
    open(path, "wb").write(b"P5\n%d %d\n255\n" % (w, h) + img.tobytes())


# tilted, cut at the top-left frame corner (test_measures_a_tilted_tag_cut_at_a_frame_corner)
cells = 10
marker = cv2.aruco.generateImageMarker(D, 521, 8 * cells, borderBits=1)
padded = np.full((10 * cells, 10 * cells), 255, np.uint8)
padded[cells : 9 * cells, cells : 9 * cells] = marker
src = np.array([[cells, cells], [9 * cells, cells], [9 * cells, 9 * cells], [cells, 9 * cells]]) - 0.5
cor = np.array([[-7.8, -8.9], [208.7, 1.4], [178.2, 210.2], [-8.7, 194.1]])
Hm = cv2.getPerspectiveTransform(src.astype(np.float32), cor.astype(np.float32))
pgm("cut_tilted.pgm", cv2.warpPerspective(padded, Hm, (544, 503), flags=cv2.INTER_AREA, borderValue=255))
# straight tag, 20 px cells, left border cut by 4 px, placed near the left of a 640x480 frame
big = cv2.resize(padded, (200, 200), interpolation=cv2.INTER_NEAREST)
img = np.full((480, 640), 255, np.uint8)
img[140:340, 0:200] = big
pgm("cut_left.pgm", np.ascontiguousarray(img[:, 20 + 4 :]))
