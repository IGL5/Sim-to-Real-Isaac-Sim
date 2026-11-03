from datetime import datetime
from pathlib import Path
import math
import numpy as np
from src.core.metadata.base_manager import BaseMetadataManager
from src.core.metadata.sim_builder import SimulationMetadata
from src.core.metadata.clean_builder import CleaningMetadata
from src.core import config


class DatasetMetadata(BaseMetadataManager):
    def __init__(self, filepath):
        super().__init__(filepath)
        self._ensure_structure()

    def _ensure_structure(self):
        """Asegura que el esquema base de un Master Dataset exista siempre."""
        if "global_totals" not in self.data or not isinstance(self.data.get("global_totals"), dict):
            self.data["global_totals"] = {}

        gt = self.data["global_totals"]
        for split in ("train", "val", "test"):
            if split not in gt or not isinstance(gt.get(split), dict):
                gt[split] = {"images": 0, "objects": 0, "backgrounds": 0}
            else:
                gt[split].setdefault("images", 0)
                gt[split].setdefault("objects", 0)
                gt[split].setdefault("backgrounds", 0)

        gt.setdefault("total_images", gt["train"]["images"] + gt["val"]["images"] + gt["test"]["images"])
        gt.setdefault("total_objects", gt["train"]["objects"] + gt["val"]["objects"] + gt["test"]["objects"])
        gt.setdefault("total_backgrounds", gt["train"]["backgrounds"] + gt["val"]["backgrounds"] + gt["test"]["backgrounds"])
        gt.setdefault("size_mb", 0.0)
        gt.setdefault("avg_image_mb", 0.0)

        if "sessions" not in self.data or not isinstance(self.data.get("sessions"), list):
            self.data["sessions"] = []

    def _get_dir_size(self, dir_path):
        """Calcula el tamaño total de un directorio en bytes de forma recursiva."""
        total = 0
        path = Path(dir_path)
        if path.exists():
            for entry in path.rglob('*'):
                if entry.is_file():
                    total += entry.stat().st_size
        return total

    @classmethod
    def _ensure_session_defaults(cls, session_data, total_images=0, total_objects=0, total_backgrounds=0):
        """
        Garantiza que un diccionario de sesión contenga todos los campos de esquema
        requeridos (generación, simulación, EDA, splits). Si faltan campos o secciones,
        inyecta datos mock/default de forma transparente para evitar fallos de lectura.
        """
        if session_data is None:
            session_data = {}

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        session_data.setdefault("batch_id", datetime.now().strftime("%Y%m%d_%H%M%S"))
        session_data.setdefault("generation_date", now_str)

        # Si no tiene campos de generación previos, se marca explícitamente como mocked
        if "config" not in session_data or "performance" not in session_data:
            session_data.setdefault("is_mocked", True)

        mock_base = SimulationMetadata.get_default_mock_data(
            total_frames=total_images,
            total_objects=total_objects,
            total_backgrounds=total_backgrounds,
            is_mocked=session_data.get("is_mocked", True)
        )

        # 1. Config
        if "config" not in session_data or not isinstance(session_data.get("config"), dict):
            session_data["config"] = mock_base["config"].copy()
        else:
            for k, v in mock_base["config"].items():
                session_data["config"].setdefault(k, v)

        # 2. Performance
        if "performance" not in session_data or not isinstance(session_data.get("performance"), dict):
            session_data["performance"] = mock_base["performance"].copy()
        else:
            for k, v in mock_base["performance"].items():
                session_data["performance"].setdefault(k, v)

        # 3. Content Density
        if "content_density" not in session_data or not isinstance(session_data.get("content_density"), dict):
            session_data["content_density"] = mock_base["content_density"].copy()
        else:
            for k, v in mock_base["content_density"].items():
                session_data["content_density"].setdefault(k, v)

        # 4. Domain Randomization
        if "domain_randomization" not in session_data or not isinstance(session_data.get("domain_randomization"), dict):
            session_data["domain_randomization"] = mock_base["domain_randomization"].copy()
        else:
            for k, v in mock_base["domain_randomization"].items():
                session_data["domain_randomization"].setdefault(k, v)

        # 5. Spatial Coverage
        if "spatial_coverage" not in session_data or not isinstance(session_data.get("spatial_coverage"), dict):
            session_data["spatial_coverage"] = mock_base["spatial_coverage"].copy()
        else:
            for k, v in mock_base["spatial_coverage"].items():
                session_data["spatial_coverage"].setdefault(k, v)

        # 6. Theoretical Distribution
        if "theoretical_distribution" not in session_data or not isinstance(session_data.get("theoretical_distribution"), dict):
            session_data["theoretical_distribution"] = mock_base["theoretical_distribution"].copy()

        # 7. Yolo Split
        if "yolo_split" not in session_data or not isinstance(session_data.get("yolo_split"), dict):
            session_data["yolo_split"] = {
                "train": {"images": 0, "objects": 0, "backgrounds": 0},
                "val": {"images": 0, "objects": 0, "backgrounds": 0},
                "test": {"images": 0, "objects": 0, "backgrounds": 0},
                "total_added": total_images
            }

        return session_data

    def record_session(self, batch_id, source_meta_path, train_stats, val_stats, test_stats, total_added_imgs):
        """
        Registra una nueva sesión (tanda de datos) y actualiza los totales históricos.
        Absorbe la información del JSON de Simulación/Limpieza (source_meta_path).
        Si source_meta_path no existe o está incompleto, genera y fusiona datos mock de simulación.
        """
        source_p = Path(source_meta_path)
        
        # Si el archivo no existe físicamente, intentar resolverlo o generarlo en el directorio
        if not source_p.exists():
            if source_p.parent.exists():
                SimulationMetadata.ensure_generation_metadata(source_p.parent)
            elif Path(config.RAW_DATA_DIR / config.FILE_GEN_META).exists():
                source_p = Path(config.RAW_DATA_DIR / config.FILE_GEN_META)
            elif Path(config.PROCESSED_DATA_DIR / config.FILE_GEN_META).exists():
                source_p = Path(config.PROCESSED_DATA_DIR / config.FILE_GEN_META)

        source_data = self.read_json(source_p)

        total_objs = train_stats.get("objects", 0) + val_stats.get("objects", 0) + test_stats.get("objects", 0)
        total_bgs = train_stats.get("backgrounds", 0) + val_stats.get("backgrounds", 0) + test_stats.get("backgrounds", 0)

        # 1. Preparar la sesión base con batch_id y fusionar datos de fuente
        session_meta = {"batch_id": batch_id}
        session_meta.update(source_data)

        # 2. Inyectar las estadísticas de división (Train/Val/Test) a esta sesión
        session_meta["yolo_split"] = {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
            "total_added": total_added_imgs
        }

        # 3. Garantizar esquema completo ante cualquier dato faltante
        session_meta = self._ensure_session_defaults(
            session_meta,
            total_images=total_added_imgs,
            total_objects=total_objs,
            total_backgrounds=total_bgs
        )

        # Guardar en el histórico de sesiones
        self.data["sessions"].append(session_meta)

        # 4. Actualizar Totales Globales del Dataset
        for split, stats in [("train", train_stats), ("val", val_stats), ("test", test_stats)]:
            self.data["global_totals"][split]["images"] += stats["images"]
            self.data["global_totals"][split]["objects"] += stats["objects"]
            self.data["global_totals"][split]["backgrounds"] += stats["backgrounds"]
            
            self.data["global_totals"]["total_images"] += stats["images"]
            self.data["global_totals"]["total_objects"] += stats["objects"]
            self.data["global_totals"]["total_backgrounds"] += stats["backgrounds"]

        # 5. Calcular el peso en disco (MB) del Dataset Procesado
        total_size_bytes = self._get_dir_size(config.DATASET_IMAGES)
        total_size_mb = round(total_size_bytes / (1024 * 1024), 2)
        
        total_imgs = self.data["global_totals"]["total_images"]
        avg_img_mb = round(total_size_mb / total_imgs, 2) if total_imgs > 0 else 0
        
        self.data["global_totals"]["size_mb"] = total_size_mb
        self.data["global_totals"]["avg_image_mb"] = avg_img_mb

    def record_degradation(self, mode, subset, ratio, processed_count, total_subset_images,
                           active_degradations, severity, new_added_images=0,
                           new_added_objects=0, new_added_backgrounds=0):
        """
        Records details of a Sim-to-Real photometric degradation session.
        Updates degradation history and global totals if dataset expansion occurred.
        """
        if "degradations" not in self.data:
            self.data["degradations"] = []

        degradation_record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "subset": subset,
            "ratio": ratio,
            "severity": severity,
            "processed_images": processed_count,
            "total_subset_images": total_subset_images,
            "active_degradations": active_degradations
        }

        self.data["degradations"].append(degradation_record)
        self.data["latest_degradation"] = degradation_record

        # En modo augment, se han creado nuevas imágenes y etiquetas
        if mode == "augment" and new_added_images > 0:
            if subset in self.data["global_totals"]:
                self.data["global_totals"][subset]["images"] += new_added_images
                self.data["global_totals"][subset]["objects"] += new_added_objects
                self.data["global_totals"][subset]["backgrounds"] += new_added_backgrounds
            
            self.data["global_totals"]["total_images"] += new_added_images
            self.data["global_totals"]["total_objects"] += new_added_objects
            self.data["global_totals"]["total_backgrounds"] += new_added_backgrounds

        # Recalcular peso en disco
        total_size_bytes = self._get_dir_size(config.DATASET_IMAGES)
        total_size_mb = round(total_size_bytes / (1024 * 1024), 2)
        total_imgs = self.data["global_totals"]["total_images"]
        avg_img_mb = round(total_size_mb / total_imgs, 2) if total_imgs > 0 else 0.0

        self.data["global_totals"]["size_mb"] = total_size_mb
        self.data["global_totals"]["avg_image_mb"] = avg_img_mb

    @classmethod
    def _scan_subset_stats(cls, img_dir, lbl_dir):
        """Escanea un subdirectorio (train/val/test) para contar imágenes, objetos y EDA."""
        stats = {
            "images": 0,
            "objects": 0,
            "backgrounds": 0,
            "eda": {
                "bbox_area": {"mean": 0.05, "median": 0.05, "std": 0.02},
                "aspect_ratio": {"mean": 1.0, "median": 1.0, "std": 0.2},
                "center_x": {"mean": 0.5, "median": 0.5, "std": 0.2},
                "center_y": {"mean": 0.5, "median": 0.5, "std": 0.2}
            }
        }
        img_p = Path(img_dir)
        if not img_p.exists():
            return stats

        valid_exts = config.VALID_IMAGE_EXTENSIONS
        images = [p for p in img_p.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
        stats["images"] = len(images)

        lbl_p = Path(lbl_dir)
        objects_count = 0
        backgrounds_count = 0

        areas, aspect_ratios, center_xs, center_ys = [], [], [], []

        for img in images:
            txt_path = lbl_p / f"{img.stem}.txt"
            if txt_path.exists():
                try:
                    with open(txt_path, "r", encoding="utf-8") as f:
                        lines = [line.strip() for line in f if line.strip()]
                    if lines:
                        objects_count += len(lines)
                        for line in lines:
                            parts = line.split()
                            if len(parts) >= 5:
                                try:
                                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                                    areas.append(w * h)
                                    aspect_ratios.append(w / h if h > 0 else 1.0)
                                    center_xs.append(cx)
                                    center_ys.append(cy)
                                except Exception:
                                    pass
                    else:
                        backgrounds_count += 1
                except Exception:
                    backgrounds_count += 1
            else:
                backgrounds_count += 1

        stats["objects"] = objects_count
        stats["backgrounds"] = backgrounds_count

        if areas:
            stats["eda"]["bbox_area"] = {
                "mean": round(float(np.mean(areas)), 4),
                "median": round(float(np.median(areas)), 4),
                "std": round(float(np.std(areas)), 4)
            }
            stats["eda"]["aspect_ratio"] = {
                "mean": round(float(np.mean(aspect_ratios)), 4),
                "median": round(float(np.median(aspect_ratios)), 4),
                "std": round(float(np.std(aspect_ratios)), 4)
            }
            stats["eda"]["center_x"] = {
                "mean": round(float(np.mean(center_xs)), 4),
                "median": round(float(np.median(center_xs)), 4),
                "std": round(float(np.std(center_xs)), 4)
            }
            stats["eda"]["center_y"] = {
                "mean": round(float(np.mean(center_ys)), 4),
                "median": round(float(np.median(center_ys)), 4),
                "std": round(float(np.std(center_ys)), 4)
            }
        return stats

    @classmethod
    def ensure_dataset_metadata(cls, processed_dir=None):
        """
        Verifica si dataset_metadata.json existe en processed_dir.
        Si falta, escanea processed_dir en busca de imágenes y etiquetas (train/val/test),
        crea un dataset_metadata.json completo con sesión mock y lo guarda en disco.
        También asegura que processed_dir tenga generation_metadata.json.
        """
        p_dir = Path(processed_dir) if processed_dir else Path(config.PROCESSED_DATA_DIR)
        meta_path = p_dir / config.FILE_DATASET_META

        manager = cls(meta_path)

        # Si ya existe y tiene sesiones completas, validar y retornar
        if meta_path.exists() and manager.data.get("sessions"):
            modified = False
            for s in manager.data["sessions"]:
                if "config" not in s or "performance" not in s:
                    cls._ensure_session_defaults(s)
                    modified = True
            if modified:
                manager.commit()
            return manager

        # Escanear imágenes de train/val/test
        img_root = p_dir / "images"
        lbl_root = p_dir / "labels"

        train_stats = cls._scan_subset_stats(img_root / "train", lbl_root / "train")
        val_stats = cls._scan_subset_stats(img_root / "val", lbl_root / "val")
        test_stats = cls._scan_subset_stats(img_root / "test", lbl_root / "test")

        total_added = train_stats["images"] + val_stats["images"] + test_stats["images"]
        batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Asegurar generation_metadata.json en p_dir
        gen_meta_path = p_dir / config.FILE_GEN_META
        if not gen_meta_path.exists():
            SimulationMetadata.ensure_generation_metadata(p_dir)

        manager.record_session(
            batch_id=batch_id,
            source_meta_path=gen_meta_path,
            train_stats=train_stats,
            val_stats=val_stats,
            test_stats=test_stats,
            total_added_imgs=total_added
        )
        manager.set_timestamp(key_name=config.UPDATE_TIMESTAMP_KEY)
        manager.commit()
        print(f"🪄 [DatasetMetadata] Auto-generated complete dataset_metadata.json at: {meta_path}")
        return manager

    # --- THE GETTER FOR THE VIEW (HTML) ---
    def get_html_summary(self):
        """
        Actúa como un ViewModel. Extrae el EDA de la última sesión
        y calcula las variables relativas de dibujo (visuals) para el HTML.
        Asegura que el DTO devuelto sea totalmente seguro y completo.
        """
        self._ensure_structure()

        summary = {
            "global_totals": self.data.get("global_totals", {}),
            "latest_session": None,
            "latest_eda": None,
            "latest_degradation": self.data.get("latest_degradation"),
            "sim_visuals": {"cov_cam": 0.0, "cov_dist": 0.0, "cov_obj": 0.0},
            "clean_stats": None,
            "dataset_visuals": {
                "area_max_side": 0.0,
                "area_min_side": 0.0,
                "ar_w": 50.0,
                "ar_h": 50.0,
                "gt_cx": 50.0,
                "gt_cy": 50.0,
                "gt_rx": 0.0,
                "gt_ry": 0.0
            }
        }

        sessions = self.data.get("sessions", [])
        if not sessions:
            return summary

        # Recuperar la última sesión y enriquecerla con defaults seguros
        raw_latest = sessions[-1]
        gt = summary["global_totals"]
        tot_imgs = gt.get("total_images", 0)
        tot_objs = gt.get("total_objects", 0)
        tot_bgs = gt.get("total_backgrounds", 0)

        latest_session = self._ensure_session_defaults(raw_latest, tot_imgs, tot_objs, tot_bgs)
        summary["latest_session"] = latest_session

        summary["sim_visuals"] = SimulationMetadata.get_html_summary_from_session(latest_session)
        summary["clean_stats"] = CleaningMetadata.get_html_summary_from_session(latest_session)

        yolo_split = latest_session.get("yolo_split") or {}
        train_split = yolo_split.get("train") or {}
        latest_eda = train_split.get("eda")
        dataset_visuals = summary["dataset_visuals"]

        # 2. Cálculos de Dibujo del EDA (Si existen)
        if latest_eda and isinstance(latest_eda, dict):
            bbox_area = latest_eda.get("bbox_area") or {}
            aspect_ratio = latest_eda.get("aspect_ratio") or {}
            center_x = latest_eda.get("center_x") or {}
            center_y = latest_eda.get("center_y") or {}

            # A) Área
            area_mean = float(bbox_area.get("mean", 0) or 0)
            area_std = float(bbox_area.get("std", 0) or 0)
            val_max = min(1.0, max(0.0, area_mean + area_std))
            val_min = max(0.0, area_mean - area_std)
            dataset_visuals["area_max_side"] = round(math.sqrt(val_max) * 100, 2) if val_max > 0 else 0.0
            dataset_visuals["area_min_side"] = round(math.sqrt(val_min) * 100, 2) if val_min > 0 else 0.0

            # B) Aspect Ratio
            ar_mean = float(aspect_ratio.get("mean", 1.0) or 1.0)
            if ar_mean <= 0:
                ar_mean = 1.0
            if ar_mean >= 1.0:
                dataset_visuals["ar_w"] = 50.0
                dataset_visuals["ar_h"] = round(50.0 / ar_mean, 2)
            else:
                dataset_visuals["ar_h"] = 50.0
                dataset_visuals["ar_w"] = round(50.0 * ar_mean, 2)

            # C) Diana Espacial
            dataset_visuals["gt_cx"] = round(float(center_x.get("mean", 0.5) or 0.5) * 100, 2)
            dataset_visuals["gt_cy"] = round(float(center_y.get("mean", 0.5) or 0.5) * 100, 2)
            dataset_visuals["gt_rx"] = round(float(center_x.get("std", 0.0) or 0.0) * 100, 2)
            dataset_visuals["gt_ry"] = round(float(center_y.get("std", 0.0) or 0.0) * 100, 2)

        summary["dataset_visuals"] = dataset_visuals
        summary["latest_eda"] = latest_eda
        return summary
