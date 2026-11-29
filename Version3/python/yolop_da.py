"""YOLOPv2 que ademas devuelve el AREA TRANSITABLE (perception.py NO se modifica).

YolopV2.__call__ de perception.py descarta la salida 'seg' (area transitable) y solo usa 'll' (lineas). Esta subclase hace
lo mismo que demo.py de YOLOPv2 pero guarda tambien la mascara del area transitable en `self.da` (HxW uint8 a 1280x720, 1 = transitable).
Uso: mask, boxes = yolo(frame); da = yolo.da
"""
import cv2
import numpy as np

from perception import INFER_H, INFER_W, YolopV2


class YolopV2DA(YolopV2):
    da = None

    def __call__(self, frame_bgr):
        from utils.utils import driving_area_mask          # YOLOPv2/utils (ya en sys.path por YolopV2.__init__)
        torch = self.torch
        im0 = cv2.resize(frame_bgr, (INFER_W, INFER_H)) if frame_bgr.shape[:2] != (INFER_H, INFER_W) else frame_bgr
        img = self.letterbox(im0, 640, stride=32)[0]
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))
        img = torch.from_numpy(img).to(self.device)
        img = img.half() if self.half else img.float()
        img /= 255.0
        img = img.unsqueeze(0)
        with torch.no_grad():
            [pred, anchor_grid], seg, ll = self.model(img)
        pred = self.split(pred, anchor_grid)
        det = self.nms(pred, self.conf, self.iou, classes=None, agnostic=False)[0]
        boxes = []
        if det is not None and len(det):
            det[:, :4] = self.scale(img.shape[2:], det[:, :4], im0.shape).round()
            boxes = [(*[float(v) for v in d[:4]], float(d[4])) for d in det]
        self.da = (driving_area_mask(seg) > 0).astype(np.uint8)
        return self.ll_mask(ll).astype(np.uint8), boxes
