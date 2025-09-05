"""
RoomScan — Lost Object Finder (Python)

Requirements:
- Python 3.10 or 3.11
- Packages (install in terminal, NOT in code):
    pip install ultralytics open_clip_torch torch torchvision torchaudio opencv-python numpy
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
import open_clip
from PIL import Image

# ------------------- Utils -------------------
def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (a @ b.T)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ------------------- Main Class -------------------
class RoomScanner:
    def __init__(self, query_path: str, source: str = "0", yolo_model: str = "yolov8n.pt",
                 clip_backbone: str = "ViT-B-32", clip_pretrained: str = "laion2b_s34b_b79k",
                 conf_thres: float = 0.15, sim_thres: float = 0.28, iou_thres: float = 0.5,
                 max_det: int = 50, device: str = "auto"):
        self.device = self._select_device(device)
        self.query_path = query_path
        self.source = int(source) if source.isdigit() else source
        self.conf_thres = conf_thres
        self.sim_thres = sim_thres
        self.iou_thres = iou_thres
        self.max_det = max_det

        self.detector = YOLO(yolo_model)
        self.clip_model, self.clip_preprocess, _ = open_clip.create_model_and_transforms(
            clip_backbone, pretrained=clip_pretrained, device=self.device
        )
        self.clip_model.eval()
        self.query_emb = self._embed_query(self.query_path)
        self.snap_dir = Path("snapshots")
        ensure_dir(self.snap_dir)

    def _select_device(self, device: str):
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _embed_query(self, img_path: str) -> torch.Tensor:
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Query image not found: {img_path}")
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        with torch.no_grad():
            q = self.clip_preprocess(pil_img).unsqueeze(0).to(self.device)
            q_emb = self.clip_model.encode_image(q)
        return F.normalize(q_emb, dim=-1)

    def _embed_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        with torch.no_grad():
            t = self.clip_preprocess(pil_img).unsqueeze(0).to(self.device)
            e = self.clip_model.encode_image(t)
        return F.normalize(e, dim=-1)

    def _draw_overlay(self, frame: np.ndarray, msg_lines: List[str]):
        y = 28
        for line in msg_lines:
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
            y += 24

    def _format_score(self, s: float) -> str:
        return f"{s:.2f}"

    def scan(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise SystemExit(f"Could not open source: {self.source}")

        last_infer = 0.0
        infer_interval = 0.25

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or cannot read frame.")
                break

            now = time.time()
            run_infer = (now - last_infer) > infer_interval
            best_hits: List[Tuple[Tuple[int,int,int,int], float]] = []

            if run_infer:
                last_infer = now
                results = self.detector.predict(source=frame, verbose=False,
                                                conf=self.conf_thres,
                                                iou=self.iou_thres,
                                                max_det=self.max_det)
                r = results[0]
                boxes = r.boxes.xyxy.cpu().numpy().astype(int) if r.boxes is not None else np.empty((0,4), dtype=int)
                candidates = []

                if len(boxes) == 0:
                    candidates.append(((0,0,frame.shape[1], frame.shape[0]), frame))
                else:
                    for (x1,y1,x2,y2) in boxes:
                        x1, y1 = max(0,x1), max(0,y1)
                        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
                        if x2 - x1 < 12 or y2 - y1 < 12: continue
                        crop = frame[y1:y2, x1:x2].copy()
                        candidates.append(((x1,y1,x2,y2), crop))

                for (xyxy, crop) in candidates:
                    emb = self._embed_crop(crop)
                    sim = float((emb @ self.query_emb.T).squeeze().item())
                    best_hits.append((xyxy, sim))

                best_hits.sort(key=lambda t: t[1], reverse=True)
                best_hits = best_hits[:5]

            vis = frame.copy()
            found_flag = False
            for (x1,y1,x2,y2), sim in best_hits:
                color = (0,180,255) if sim < self.sim_thres else (0,200,0)
                cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
                cv2.putText(vis, f"sim {self._format_score(sim)}", (x1, max(20,y1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                if sim >= self.sim_thres:
                    found_flag = True

            guidance = [
                "RoomScan — Lost-Object Finder",
                f"Query: {Path(self.query_path).name} | Device: {self.device} | Press 'q' to quit, 's' to snapshot",
                "Tip: move slowly, cover all shelves; open drawers/cupboards before scanning.",
                f"Status: {'POSSIBLE MATCH!' if found_flag else 'scanning…'} (threshold={self.sim_thres:.2f})",
            ]
            self._draw_overlay(vis, guidance)

            cv2.imshow("RoomScan — Lost-Object Finder", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                out_path = self.snap_dir / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(out_path), vis)
                print(f"Saved {out_path}")

        cap.release()
        cv2.destroyAllWindows()


# ------------------- Entrypoint -------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lost-Object Finder — RoomScan (CLIP + YOLO)")
    parser.add_argument("--query", type=str, required=True, help="Path to a clear photo of the lost object")
    parser.add_argument("--source", type=str, default="0", help="Video source: 0 for webcam, or IP camera URL")
    parser.add_argument("--sim_thres", type=float, default=0.28, help="Similarity threshold to flag possible match")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO confidence threshold for proposals")
    parser.add_argument("--yolo", type=str, default="yolov8n.pt", help="YOLO model weights")
    parser.add_argument("--clip_backbone", type=str, default="ViT-B-32", help="CLIP backbone")
    parser.add_argument("--clip_preset", type=str, default="laion2b_s34b_b79k", help="CLIP pretrained tag")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto")
    args = parser.parse_args()

    scanner = RoomScanner(
        query_path=args.query,
        source=args.source,
        yolo_model=args.yolo,
        clip_backbone=args.clip_backbone,
        clip_pretrained=args.clip_preset,
        conf_thres=args.conf,
        sim_thres=args.sim_thres,
        device=args.device,
    )
    scanner.scan()
