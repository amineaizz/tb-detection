import cv2
import numpy as np

from src.detection.baseline_hsv import detecter_hsv

VIOLET_BGR = (150, 30, 110)
FOND_BGR = (225, 215, 200)


def _plage():
    h, s, v = cv2.cvtColor(np.uint8([[VIOLET_BGR]]), cv2.COLOR_BGR2HSV)[0, 0]
    return (max(h - 10, 0), max(s - 40, 0), max(v - 40, 0)), (min(h + 10, 179), 255, 255)


def _image(largeur=640, hauteur=480):
    return np.full((hauteur, largeur, 3), FOND_BGR, dtype=np.uint8)


def test_detecte_un_bacille():
    img = _image()
    img[200:215, 300:333] = VIOLET_BGR            # bacille 33 x 15 px
    bas, haut = _plage()
    dets = detecter_hsv(img, bas, haut)
    assert len(dets) == 1
    assert np.allclose(dets[0][:4], [300, 200, 333, 215])


def test_ignore_le_bruit_trop_petit():
    img = _image()
    img[100:103, 100:103] = VIOLET_BGR            # 9 px < aire_min
    bas, haut = _plage()
    assert len(detecter_hsv(img, bas, haut)) == 0


def test_ignore_les_taches_trop_grandes():
    img = _image()
    img[50:200, 50:200] = VIOLET_BGR              # 22 500 px > aire_max
    bas, haut = _plage()
    assert len(detecter_hsv(img, bas, haut)) == 0


def test_image_vide():
    bas, haut = _plage()
    assert detecter_hsv(_image(), bas, haut).shape == (0, 5)


def test_boites_remises_a_l_echelle_de_l_image_d_origine():
    img = _image(largeur=1280, hauteur=960)
    img[400:430, 600:666] = VIOLET_BGR            # 66 x 30 px (= 33 x 15 a 640 px)
    bas, haut = _plage()
    dets = detecter_hsv(img, bas, haut)
    assert len(dets) == 1
    assert np.allclose(dets[0][:4], [600, 400, 666, 430], atol=3)
