from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
}

REQUIRED_FILES = (
    "konfigurasi_eksperimen.json",
    "model/a_ga_cnn_transfer.pt",
    "model/b_ct_wgap_ecpe.pt",
)

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "47534e27c9851bb1128ccc0102f1145e27f23f98/"
    "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)
YUNET_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"

ACCENT_BY_DECISION = {
    "MENGANTUK": (244, 63, 94),       # Coral / Rose
    "PERIKSA ULANG": (245, 158, 11),  # Amber / Gold
    "NORMAL": (16, 185, 129),         # Emerald
    "TUNDA": (56, 189, 248),          # Sky Cyan
}


class GACNN(nn.Module):
    """Arsitektur GA-CNN transfer (input grayscale 1x48x48)."""

    def __init__(self, layer_genes: list[dict[str, Any]], n_classes: int = 2) -> None:
        super().__init__()
        if not layer_genes:
            raise ValueError("CNN harus memiliki minimal satu lapisan konvolusi.")
        parts: list[nn.Module] = []
        channels = 1
        for i, gene in enumerate(layer_genes):
            filters = int(gene["filters"])
            kernel = int(gene["kernel"])
            parts += [
                nn.Conv2d(channels, filters, kernel, padding=kernel // 2),
                nn.BatchNorm2d(filters),
                ACTIVATIONS[gene["conv_act"]](),
                nn.Dropout2d(float(gene["conv_drop"])),
            ]
            if i % 2 == 1:
                parts.append(nn.MaxPool2d(2))
            channels = filters
        self.features = nn.Sequential(*parts, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        last = layer_genes[-1]
        dense_units = int(last["dense"])
        self.classifier = nn.Sequential(
            nn.Linear(channels, dense_units),
            ACTIVATIONS[last["dense_act"]](),
            nn.Dropout(float(last["dense_drop"])),
            nn.Linear(dense_units, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ViTPazandeh(nn.Module):
    """CT, WGAP, dan ECPE di atas backbone ViT."""

    def __init__(
        self,
        vit_backbone: str,
        mode: str = "ct_wgap_ecpe",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        valid = {"ct", "ct_gap", "wgap", "ct_wgap", "ct_wgap_ecpe"}
        if mode not in valid:
            raise ValueError(f"Mode ViT tidak dikenal: {mode}")
        self.mode = mode
        self.vit = timm.create_model(vit_backbone, pretrained=pretrained, num_classes=0)
        dim = self.vit.num_features
        self.grid = self.vit.patch_embed.grid_size
        self.wgap_score = nn.Linear(dim, 1) if "wgap" in mode else None
        self.local_cpe = (
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
            if mode == "ct_wgap_ecpe"
            else None
        )
        self.global_cpe = (
            nn.Conv2d(dim, dim, 13, padding=6, groups=dim)
            if mode == "ct_wgap_ecpe"
            else None
        )
        head_dim = 2 * dim if mode.startswith("ct_") else dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Dropout(0.2),
            nn.Linear(head_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 2),
        )

    def apply_cpe(self, tokens: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        cls, patch = tokens[:, :1], tokens[:, 1:]
        b, n, d = patch.shape
        h, w = self.grid
        if n != h * w:
            raise ValueError(f"Jumlah patch {n} tidak sama dengan grid {h}x{w}.")
        spatial = patch.transpose(1, 2).reshape(b, d, h, w)
        spatial = spatial + conv(spatial)
        return torch.cat([cls, spatial.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, x: torch.Tensor, return_map: bool = False):
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"ViT memerlukan tensor (B,3,224,224); diterima {tuple(x.shape)}"
            )
        patch = self.vit.patch_embed(x)
        cls = self.vit.cls_token.expand(len(x), -1, -1)
        tokens = torch.cat([cls, patch], dim=1)
        tokens = self.vit.pos_drop(tokens + self.vit.pos_embed)
        if hasattr(self.vit, "patch_drop"):
            tokens = self.vit.patch_drop(tokens)
        if hasattr(self.vit, "norm_pre"):
            tokens = self.vit.norm_pre(tokens)

        n_blocks = len(self.vit.blocks)
        last_block = n_blocks - 1
        local_positions = {
            max(0, n_blocks // 4 - 1),
            max(0, n_blocks // 2 - 1),
            max(0, 3 * n_blocks // 4 - 1),
        }
        for i, block in enumerate(self.vit.blocks):
            tokens = block(tokens)
            if self.local_cpe is not None and i in local_positions:
                tokens = self.apply_cpe(tokens, self.local_cpe)
            if self.global_cpe is not None and i == last_block:
                tokens = self.apply_cpe(tokens, self.global_cpe)

        tokens = self.vit.norm(tokens)
        class_token, spatial_tokens = tokens[:, 0], tokens[:, 1:]
        weights = None
        pooled = None
        if self.wgap_score is not None:
            weights = torch.softmax(self.wgap_score(spatial_tokens), dim=1)
            pooled = (weights * spatial_tokens).sum(dim=1)
        elif self.mode == "ct_gap":
            pooled = spatial_tokens.mean(dim=1)

        if self.mode == "ct":
            representation = class_token
        elif self.mode == "wgap":
            representation = pooled
        else:
            representation = torch.cat([class_token, pooled], dim=1)

        logits = self.head(representation)
        if return_map:
            return logits, (weights.squeeze(-1) if weights is not None else None)
        return logits


def prepare_demo(im: Image.Image, kind: str) -> torch.Tensor:
    """Konversi citra PIL menjadi tensor input identik dengan pipeline training."""
    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
    resampling = (
        Image.Resampling.BILINEAR
        if hasattr(Image, "Resampling")
        else Image.BILINEAR
    )
    if kind == "A":
        gray = im_rgb.convert("L").resize((48, 48), resampling)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        return torch.from_numpy(arr)[None, None, :, :]

    resized = im_rgb.resize((224, 224), resampling)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # H, W, 3
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1))[None, :, :, :]
    return tensor


def temperature_scale(p: float, temp: float) -> float:
    p_clip = float(np.clip(float(p), 1e-6, 1.0 - 1e-6))
    logit = np.log(p_clip / (1.0 - p_clip)) / float(temp)
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0))))


def find_default_model_dir(app_dir: Path) -> Path | None:
    """Cari folder paket model yang sudah tersedia secara lokal."""
    candidates = [
        Path("D:/FINAL_PROJEK_KANTUK_HASIL"),
        app_dir / "demo_kantuk_model",
        app_dir / "hasil_final_projek_kantuk",
    ]
    for candidate in candidates:
        ok, _ = validate_model_dir(candidate)
        if ok:
            return candidate
    return None


def validate_model_dir(root: Path) -> tuple[bool, list[str]]:
    """Periksa apakah folder memuat konfigurasi dan kedua model utama."""
    if not root.is_dir():
        return False, list(REQUIRED_FILES)
    missing = [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]
    return len(missing) == 0, missing


def _extract_zip_archive(archive: ZipFile, target_dir: Path) -> Path:
    """Ekstrak aman berkas wajib dari objek ZipFile ke target_dir."""
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    needed_map = {
        "konfigurasi_eksperimen.json": target_dir / "konfigurasi_eksperimen.json",
        "a_ga_cnn_transfer.pt": target_dir / "model" / "a_ga_cnn_transfer.pt",
        "b_ct_wgap_ecpe.pt": target_dir / "model" / "b_ct_wgap_ecpe.pt",
    }
    found: dict[str, str] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        member_path = Path(info.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"Path ZIP tidak aman: {info.filename}")
        base = member_path.name
        if base in needed_map:
            if base in found:
                raise ValueError(f"Berkas ganda di dalam ZIP: {base}")
            found[base] = info.filename

    missing = [name for name in needed_map if name not in found]
    if missing:
        raise ValueError(
            "ZIP tidak memuat seluruh berkas wajib: " + ", ".join(missing)
        )

    for base, dest in needed_map.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(found[base]) as src, dest.open("wb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)

    return target_dir


def extract_model_zip(zip_bytes: bytes, target_dir: Path) -> Path:
    """Ekstrak aman berkas wajib dari bytes ZIP ke target_dir."""
    with ZipFile(io.BytesIO(zip_bytes)) as archive:
        return _extract_zip_archive(archive, target_dir)


def extract_model_zip_path(zip_path: Path, target_dir: Path) -> Path:
    """Ekstrak aman berkas wajib langsung dari berkas ZIP di disk tanpa memuat seluruh ZIP ke RAM."""
    zip_file = Path(zip_path).expanduser().resolve()
    if not zip_file.is_file():
        raise FileNotFoundError(f"Berkas ZIP tidak ditemukan: {zip_file}")
    with ZipFile(zip_file) as archive:
        return _extract_zip_archive(archive, target_dir)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FaceDetector:
    """Detektor wajah YuNet (prioritas utama) dengan fallback Haar Cascade offline."""

    def __init__(self, assets_dir: Path) -> None:
        self.assets_dir = Path(assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.yunet = None
        self.haar = None
        self.backend_name = "Tidak aktif"
        self._init_detector()

    def _init_detector(self) -> None:
        onnx_path = self.assets_dir / "face_detection_yunet_2026may.onnx"
        if hasattr(cv2, "FaceDetectorYN"):
            try:
                if not onnx_path.is_file() or _sha256(onnx_path) != YUNET_SHA256:
                    with urllib.request.urlopen(YUNET_URL, timeout=10) as resp:
                        onnx_path.write_bytes(resp.read())
                if onnx_path.is_file() and _sha256(onnx_path) == YUNET_SHA256:
                    self.yunet = cv2.FaceDetectorYN.create(
                        str(onnx_path), "", (320, 320), 0.6, 0.3, 5000
                    )
                    self.backend_name = "OpenCV YuNet"
                    return
            except Exception:
                pass

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.is_file():
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if not cascade.empty():
                self.haar = cascade
                self.backend_name = "OpenCV Haar Cascade (Offline)"

    def detect(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, float | None, str]:
        height, width = rgb.shape[:2]
        with self.lock:
            if self.yunet is not None:
                scale = min(1.0, 640.0 / max(height, width))
                small_size = (
                    max(32, round(width * scale)),
                    max(32, round(height * scale)),
                )
                small = cv2.resize(rgb, small_size, interpolation=cv2.INTER_AREA)
                self.yunet.setInputSize(small_size)
                _, faces = self.yunet.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
                if faces is not None and len(faces) > 0:
                    face = max(faces, key=lambda row: row[2] * row[3])
                    x, y, w, h = (face[:4] / scale).tolist()
                    conf = float(face[14])
                    crop, box = self._crop_with_margin(rgb, x, y, w, h)
                    return crop, box, conf, self.backend_name

            if self.haar is not None:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                faces = self.haar.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(max(30, min(height, width) // 10),) * 2,
                )
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                    crop, box = self._crop_with_margin(rgb, x, y, w, h)
                    return crop, box, None, self.backend_name

        return None, None, None, self.backend_name

    @staticmethod
    def _crop_with_margin(
        rgb: np.ndarray, x: float, y: float, w: float, h: float
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        height, width = rgb.shape[:2]
        margin = 0.15 * max(w, h)
        x0 = max(0, int(x - margin))
        y0 = max(0, int(y - margin))
        x1 = min(width, int(x + w + margin))
        y1 = min(height, int(y + h + margin))
        if x1 <= x0 or y1 <= y0:
            return None, None
        return rgb[y0:y1, x0:x1], (x0, y0, x1, y1)


def draw_face_box(
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    label_text: str,
    accent_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Gambar kotak wajah bergaya modern dengan sudut siku tebal dan label pill."""
    canvas = rgb.copy()
    height, width = canvas.shape[:2]
    x0, y0, x1, y1 = box
    x0 = max(0, min(width - 2, x0))
    y0 = max(0, min(height - 2, y0))
    x1 = max(x0 + 1, min(width - 1, x1))
    y1 = max(y0 + 1, min(height - 1, y1))

    box_w = x1 - x0
    box_h = y1 - y0
    base_thick = max(2, int(round(min(height, width) / 220)))
    corner_thick = max(3, base_thick + 2)
    corner_len = max(12, min(40, int(min(box_w, box_h) * 0.22)))

    # Garis bingkai halus semi-transparan
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), accent_rgb, base_thick)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)

    # Sudut siku tebal (corner brackets)
    corners = [
        ((x0, y0), (x0 + corner_len, y0), (x0, y0 + corner_len)),
        ((x1, y0), (x1 - corner_len, y0), (x1, y0 + corner_len)),
        ((x0, y1), (x0 + corner_len, y1), (x0, y1 - corner_len)),
        ((x1, y1), (x1 - corner_len, y1), (x1, y1 - corner_len)),
    ]
    for p_corner, p_h, p_v in corners:
        cv2.line(canvas, p_corner, p_h, accent_rgb, corner_thick, cv2.LINE_AA)
        cv2.line(canvas, p_corner, p_v, accent_rgb, corner_thick, cv2.LINE_AA)

    # Pill label di atas kotak wajah (atau di dalam bagian atas jika mepet tepi atas)
    if label_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.8, width / 950.0))
        text_thick = max(1, int(round(font_scale * 2)))
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thick)
        pad_x, pad_y = 10, 6
        pill_w = tw + 2 * pad_x
        pill_h = th + baseline + 2 * pad_y

        px0 = max(0, min(width - pill_w - 1, x0))
        if y0 - pill_h - 4 >= 0:
            py0 = y0 - pill_h - 4
        else:
            py0 = min(height - pill_h - 1, y0 + 4)
        px1 = min(width - 1, px0 + pill_w)
        py1 = min(height - 1, py0 + pill_h)

        pill_overlay = canvas.copy()
        cv2.rectangle(pill_overlay, (px0, py0), (px1, py1), accent_rgb, -1)
        cv2.addWeighted(pill_overlay, 0.88, canvas, 0.12, 0.0, canvas)
        cv2.putText(
            canvas,
            label_text,
            (px0 + pad_x, py0 + pad_y + th),
            font,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return canvas


def make_attention_overlay(
    face_rgb: np.ndarray, weights: np.ndarray, grid: tuple[int, int]
) -> np.ndarray:
    """Buat overlay peta atensi WGAP (ViT) di atas potongan wajah 224x224."""
    face_224 = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    h_grid, w_grid = int(grid[0]), int(grid[1])
    attn = np.asarray(weights, dtype=np.float32).reshape(-1)
    if attn.size != h_grid * w_grid:
        return face_224
    attn_map = attn.reshape(h_grid, w_grid)
    min_val, max_val = float(attn_map.min()), float(attn_map.max())
    if max_val - min_val > 1e-8:
        attn_norm = (attn_map - min_val) / (max_val - min_val)
    else:
        attn_norm = np.zeros_like(attn_map)
    attn_uint8 = np.clip(attn_norm * 255.0, 0, 255).astype(np.uint8)
    attn_resized = cv2.resize(attn_uint8, (224, 224), interpolation=cv2.INTER_CUBIC)
    heatmap_bgr = cv2.applyColorMap(attn_resized, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(face_224, 0.58, heatmap_rgb, 0.42, 0.0)
    return blended


class DrowsinessEngine:
    """Mesin inferensi lokal untuk GA-CNN transfer, ViT ct_wgap_ecpe, dan Fusi."""

    def __init__(self, model_dir: Path, assets_dir: Path) -> None:
        self.model_dir = Path(model_dir).resolve()
        ok, missing = validate_model_dir(self.model_dir)
        if not ok:
            raise FileNotFoundError(
                f"Berkas model belum lengkap di {self.model_dir}: {', '.join(missing)}"
            )

        config_path = self.model_dir / "konfigurasi_eksperimen.json"
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.best_layers = self.config["ga_layers"]
        self.vit_backbone = self.config["vit_backbone"]
        self.temperatures = self.config["temperatures"]
        self.thresholds = self.config["thresholds"]
        self.fusion_weight = float(self.config["fusion_weight_ga"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.ga_model = GACNN(self.best_layers, 2)
        ga_ckpt = torch.load(
            self.model_dir / "model" / "a_ga_cnn_transfer.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.ga_model.load_state_dict(ga_ckpt["state_dict"])
        self.ga_model.to(self.device).eval()

        self.vit_model = ViTPazandeh(
            self.vit_backbone, mode="ct_wgap_ecpe", pretrained=False
        )
        vit_ckpt = torch.load(
            self.model_dir / "model" / "b_ct_wgap_ecpe.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.vit_model.load_state_dict(vit_ckpt["state_dict"])
        self.vit_model.to(self.device).eval()

        self.face_detector = FaceDetector(assets_dir)
        self.lock = threading.RLock()

    def _fused(self, scores: dict[str, float]) -> float:
        return (
            self.fusion_weight * scores["GA-CNN transfer"]
            + (1.0 - self.fusion_weight) * scores["ViT ct_wgap_ecpe"]
        )

    def predict(
        self, image: Image.Image, already_cropped: bool = False
    ) -> dict[str, Any]:
        im_rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(im_rgb.size) < 40:
            raise ValueError(
                "Gambar terlalu kecil. Pilih foto wajah berukuran minimal 40 piksel."
            )

        rgb_np = np.asarray(im_rgb, dtype=np.uint8)
        height, width = rgb_np.shape[:2]

        if already_cropped:
            crop_np = rgb_np
            box = (0, 0, width - 1, height - 1)
            face_confidence = None
            detector_name = "Potongan Langsung"
        else:
            crop_np, box, face_confidence, detector_name = self.face_detector.detect(
                rgb_np
            )

        if crop_np is None or box is None:
            return {
                "status": "WAJAH TIDAK DITEMUKAN",
                "keputusan_utama": "WAJAH TIDAK DITEMUKAN",
                "annotated_image": rgb_np,
                "crop_rgb_preview": None,
                "crop_gray_preview": None,
                "attention_overlay": None,
                "table_rows": [],
                "scores": {},
                "thresholds": {},
                "decisions": {},
                "gray_mean": None,
                "low_light_warning": False,
                "face_confidence": None,
                "detector_name": detector_name,
                "already_cropped": already_cropped,
                "report_json": {
                    "status": "Wajah tidak ditemukan pada gambar.",
                    "saran": (
                        "Unggah foto wajah yang lebih jelas, atau centang "
                        "'Wajah sudah dipotong dekat (wajah saja)'."
                    ),
                    "detektor_wajah": detector_name,
                },
            }

        crop_pil = Image.fromarray(crop_np)
        gray_arr = np.asarray(crop_pil.convert("L"), dtype=np.float32)
        gray_mean = float(gray_arr.mean())

        resampling = (
            Image.Resampling.BILINEAR
            if hasattr(Image, "Resampling")
            else Image.BILINEAR
        )
        gray_48 = np.asarray(
            crop_pil.convert("L").resize((48, 48), resampling), dtype=np.uint8
        )
        crop_gray_preview = cv2.cvtColor(
            cv2.resize(gray_48, (192, 192), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2RGB,
        )
        crop_rgb_preview = cv2.resize(crop_np, (224, 224), interpolation=cv2.INTER_AREA)

        if gray_mean < 25.0:
            annotated = draw_face_box(
                rgb_np, box, "TUNDA: TERLALU GELAP", ACCENT_BY_DECISION["TUNDA"]
            )
            return {
                "status": "TUNDA KEPUTUSAN",
                "keputusan_utama": "TUNDA KEPUTUSAN",
                "annotated_image": annotated,
                "crop_rgb_preview": crop_rgb_preview,
                "crop_gray_preview": crop_gray_preview,
                "attention_overlay": None,
                "table_rows": [],
                "scores": {},
                "thresholds": {},
                "decisions": {},
                "gray_mean": round(gray_mean, 1),
                "low_light_warning": True,
                "face_confidence": face_confidence,
                "detector_name": detector_name,
                "already_cropped": already_cropped,
                "report_json": {
                    "status": "Tunda keputusan: gambar terlalu gelap.",
                    "rata_rata_kecerahan_wajah": round(gray_mean, 1),
                    "detektor_wajah": detector_name,
                },
            }

        with self.lock, torch.no_grad():
            x_ga = prepare_demo(crop_pil, "A").to(self.device)
            raw_ga = torch.softmax(self.ga_model(x_ga), dim=1)[0, 1].item()

            x_vit = prepare_demo(crop_pil, "B").to(self.device)
            logits_vit, wgap_weights = self.vit_model(x_vit, return_map=True)
            raw_vit = torch.softmax(logits_vit, dim=1)[0, 1].item()

        scores: dict[str, float] = {
            "GA-CNN transfer": temperature_scale(
                raw_ga, self.temperatures["GA-CNN transfer"]
            ),
            "ViT ct_wgap_ecpe": temperature_scale(
                raw_vit, self.temperatures["ViT ct_wgap_ecpe"]
            ),
        }
        scores["Fusi"] = float(self._fused(scores))

        decisions: dict[str, str] = {}
        thresholds_used: dict[str, float] = {}
        table_rows: list[dict[str, Any]] = []
        for name in ("Fusi", "GA-CNN transfer", "ViT ct_wgap_ecpe"):
            score = scores[name]
            threshold = float(self.thresholds[name])
            thresholds_used[name] = threshold
            if abs(score - threshold) <= 0.08:
                decision = "PERIKSA ULANG"
            elif score >= threshold:
                decision = "MENGANTUK"
            else:
                decision = "NORMAL"
            decisions[name] = decision
            table_rows.append(
                {
                    "Model": name,
                    "Skor Mengantuk": round(score, 4),
                    "Ambang": round(threshold, 4),
                    "Keputusan": decision,
                }
            )

        main_decision = decisions["Fusi"]
        accent = ACCENT_BY_DECISION.get(main_decision, ACCENT_BY_DECISION["TUNDA"])
        box_label = f"{main_decision} ({scores['Fusi']:.2%})"
        annotated = draw_face_box(rgb_np, box, box_label, accent)

        attention_overlay = None
        if wgap_weights is not None:
            weights_np = wgap_weights[0].detach().cpu().numpy()
            attention_overlay = make_attention_overlay(
                crop_rgb_preview, weights_np, self.vit_model.grid
            )

        low_light_warning = gray_mean < 55.0
        report_json = {
            "status": (
                "Wajah ditemukan, tetapi pencahayaan agak redup; periksa ulang bila ragu."
                if low_light_warning
                else "Wajah ditemukan; hasil indikatif dari satu gambar."
            ),
            "keputusan_utama": main_decision,
            "skor_fusi": round(scores["Fusi"], 4),
            "ambang_fusi": round(thresholds_used["Fusi"], 4),
            "rata_rata_kecerahan_wajah": round(gray_mean, 1),
            "cahaya_redup": low_light_warning,
            "detektor_wajah": detector_name,
            "confidence_detektor_wajah": (
                round(face_confidence, 4) if face_confidence is not None else None
            ),
            "wajah_sudah_dipotong": already_cropped,
            "skor_tiap_model": {k: round(v, 4) for k, v in scores.items()},
            "ambang_tiap_model": {k: round(v, 4) for k, v in thresholds_used.items()},
            "keputusan_tiap_model": decisions,
            "catatan": (
                "Skor demo adalah keluaran model terkalibrasi pada satu foto wajah, "
                "bukan diagnosis medis atau alat keselamatan berkendara yang tervalidasi."
            ),
        }

        return {
            "status": "OK",
            "keputusan_utama": main_decision,
            "annotated_image": annotated,
            "crop_rgb_preview": crop_rgb_preview,
            "crop_gray_preview": crop_gray_preview,
            "attention_overlay": attention_overlay,
            "table_rows": table_rows,
            "scores": scores,
            "thresholds": thresholds_used,
            "decisions": decisions,
            "gray_mean": round(gray_mean, 1),
            "low_light_warning": low_light_warning,
            "face_confidence": face_confidence,
            "detector_name": detector_name,
            "already_cropped": already_cropped,
            "report_json": report_json,
        }
