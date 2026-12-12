import numpy as np

from src.detection.tiling import (apparier, detecter_par_tuiles, nms, tuiles,
                                  vers_boxes_json)


def test_tuiles_couvrent_toute_l_image():
    h, w = 1000, 1500
    masque = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in tuiles(h, w, taille=640, chevauchement=0.2):
        assert x1 - x0 <= 640 and y1 - y0 <= 640
        masque[y0:y1, x0:x1] = True
    assert masque.all()


def test_image_plus_petite_qu_une_tuile():
    assert tuiles(300, 400) == [(0, 0, 400, 300)]


def test_nms_supprime_les_doublons():
    dets = [[10, 10, 50, 50, 0.9], [12, 12, 52, 52, 0.6], [200, 200, 240, 240, 0.8]]
    out = nms(dets, iou_seuil=0.5)
    assert len(out) == 2
    assert out[0][4] == 0.9      # la meilleure est gardee


def test_nms_vide():
    assert nms([]).shape == (0, 5)


def test_detection_dans_le_repere_de_l_image():
    image = np.zeros((1000, 1500, 3), dtype=np.uint8)
    cible = (700, 500, 740, 530)   # x1, y1, x2, y2 dans l'image entiere
    image[cible[1]:cible[3], cible[0]:cible[2], 0] = 255

    def faux_modele(tuile):
        ys, xs = np.nonzero(tuile[:, :, 0])
        if len(xs) == 0:
            return np.zeros((0, 5))
        return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9]])

    dets = detecter_par_tuiles(image, faux_modele)
    assert len(dets) == 1        # vu par plusieurs tuiles, fusionne par la NMS
    assert np.allclose(dets[0][:4], cible)


def test_apparier():
    preds = [[10, 10, 50, 50, 0.9], [300, 300, 340, 340, 0.8]]
    gts = [[12, 12, 52, 52], [500, 500, 540, 540]]
    assert apparier(preds, gts) == (1, 1, 1)   # 1 TP, 1 FP, 1 FN


def test_apparier_sans_verite_terrain():
    assert apparier([[0, 0, 10, 10, 0.9]], np.zeros((0, 4))) == (0, 1, 0)


def test_vers_boxes_json():
    out = vers_boxes_json(np.array([[10.0, 20.0, 50.0, 60.0, 0.9]]))
    assert out == [{"bbox": [30.0, 40.0, 40.0, 40.0], "confidence": 0.9}]
