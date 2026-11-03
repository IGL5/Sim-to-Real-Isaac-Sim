import time
from datetime import datetime
from pathlib import Path
from src.core.metadata.base_manager import BaseMetadataManager
from src.core import config


class SimulationMetadata(BaseMetadataManager):
    def __init__(self, filepath):
        super().__init__(filepath)

    def record_config(self, width, height, renderer, world_limits, rt_subframes):
        self.update_section("config", {
            "width": width,
            "height": height,
            "renderer": renderer,
            "world_limits": world_limits,
            "rt_subframes": rt_subframes
        })

    def record_performance(self, requested_frames, generated_frames, attempts, start_time_secs, was_interrupted=False):
        """ 
        The Builder calculates the elapsed time and efficiencies.
        The simulator only passes 'when it started' and 'how many frames it made'.
        """
        total_time_secs = time.time() - start_time_secs
        safe_frames = max(1, generated_frames)
        efficiency = round((generated_frames / attempts) * 100, 2) if attempts > 0 else 0
        avg_time = round(total_time_secs / safe_frames, 2)

        self.update_section("performance", {
            "total_frames_requested": requested_frames,
            "total_frames_generated": generated_frames,
            "total_attempts": attempts,
            "generation_efficiency_percent": efficiency,
            "total_time_seconds": round(total_time_secs, 2),
            "average_time_per_frame_seconds": avg_time,
            "was_interrupted": was_interrupted
        })

    def record_content_density(self, total_detectables, total_distractors, empty_frames, generated_frames):
        safe_frames = max(1, generated_frames)
        
        self.update_section("content_density", {
            "average_detectables_per_frame": round(total_detectables / safe_frames, 2),
            "average_distractors_per_frame": round(total_distractors / safe_frames, 2),
            "empty_target_frames": empty_frames,
            "total_detectables_spawned": total_detectables
        })

    def record_domain_randomization(self, sky_active, terrain_active, hdr_range, hdrs_avail, mats_loaded, obj_configs, dist_configs, distinct_objs, distinct_dists):
        """
        The simulator passes the 'raw' lists (with duplicates). 
        The Builder takes care of cleaning them and extracting the unique values.
        """

        obj_mat_randomized = []
        for k, v in obj_configs.items():
            if v.get('active', True) and v.get('randomize_materials'):
                obj_mat_randomized.extend(v['randomize_materials'])

        dist_mat_randomized = []
        for k, v in dist_configs.items():
            if v.get('active', True) and v.get('randomize_materials'):
                dist_mat_randomized.extend(v['randomize_materials'])

        self.update_section("domain_randomization", {
            "sky_active": sky_active,
            "terrain_active": terrain_active,
            "hdr_intensity_range": hdr_range,
            "hdr_maps_available": hdrs_avail,
            "pbr_materials_loaded": mats_loaded,
            "object_materials_randomized": list(set(obj_mat_randomized)),
            "distractor_materials_randomized": list(set(dist_mat_randomized)),
            "distinct_assets_used": {
                "objects": distinct_objs,
                "distractors": distinct_dists
            }
        })

    def record_spatial_coverage(self, cam_dist, cam_height, obj_max_rad, dist_max_rad):
        self.update_section("spatial_coverage", {
            "camera_distance_range": cam_dist,
            "camera_height_range": cam_height,
            "objects_max_radius": obj_max_rad,
            "distractor_max_radius": dist_max_rad
        })

    def build_theoretical_distribution(self, sim_config):
        """
        Calculates the theoretical distribution based on the Expected Value of a weighted sampling process.
        """
        dist_dict = {}
        
        # --- 1. Detectables ---
        obj_budget_max = sim_config.OBJECTS_BUDGET_RANGE[1]
        active_objs = {k: v for k, v in sim_config.OBJECTS_CONFIG.items() if v.get('active', True)}
        total_obj_weight = sum(v.get('selection_weight', 1) for v in active_objs.values())
        
        if total_obj_weight > 0:
            # A) Expected average cost per draw
            expected_cost_per_draw = sum(
                (v.get('selection_weight', 1) / total_obj_weight) * v.get('cost_units', 1.0) 
                for v in active_objs.values()
            )
            # B) How many objects we expect to generate in total before the budget runs out
            expected_total_draws = obj_budget_max / expected_cost_per_draw if expected_cost_per_draw > 0 else 0
            
            # C) Distribute that total according to the pure probability of each one
            for k, v in active_objs.items():
                prob = v.get('selection_weight', 1) / total_obj_weight
                expected_count = expected_total_draws * prob
                dist_dict[k] = {"type": "detectable", "expected_max_count": expected_count}

        # --- 2. Distractors ---
        dist_budget_max = sim_config.DISTRACTOR_BUDGET_RANGE[1]
        active_dists = {k: v for k, v in sim_config.DISTRACTOR_CONFIG.items() if v.get('active', True)}
        total_dist_weight = sum(v.get('selection_weight', 1) for v in active_dists.values())
        
        if total_dist_weight > 0:
            expected_cost_per_draw_dist = sum(
                (v.get('selection_weight', 1) / total_dist_weight) * v.get('cost_units', 1.0) 
                for v in active_dists.values()
            )
            expected_total_draws_dist = dist_budget_max / expected_cost_per_draw_dist if expected_cost_per_draw_dist > 0 else 0
            
            for k, v in active_dists.items():
                prob = v.get('selection_weight', 1) / total_dist_weight
                expected_count = expected_total_draws_dist * prob
                dist_dict[k] = {"type": "distractor", "expected_max_count": expected_count}
                
        # --- 3. Normalize to percentages ---
        total_expected = sum(item["expected_max_count"] for item in dist_dict.values())
        for k in dist_dict.keys():
            dist_dict[k]["percentage"] = round((dist_dict[k]["expected_max_count"] / total_expected) * 100, 2) if total_expected > 0 else 0
            dist_dict[k]["expected_max_count"] = round(dist_dict[k]["expected_max_count"], 1)

        self.update_section("theoretical_distribution", dist_dict)

    # --- MOCKED DATA GENERATOR & SAFETY DEFAULTS ---
    @classmethod
    def get_default_mock_data(cls, total_frames=0, width=640, height=640, total_objects=0, total_backgrounds=0,
                              class_names=None, is_mocked=True, renderer="External / Injected (Mocked)"):
        """
        Generates a robust fallback/mocked dictionary containing all required
        schema fields for simulation generation metadata.
        """
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        safe_frames = max(1, total_frames) if total_frames > 0 else 1
        avg_det = round(total_objects / safe_frames, 2) if total_frames > 0 else 0.0

        if not class_names:
            try:
                from src.core.utils import project_utils as pu
                class_names = pu.get_project_classes()
            except Exception:
                class_names = []

        distinct_objects = {c: 1 for c in class_names} if class_names else {}
        theo_dist = {}
        if class_names:
            pct = round(100.0 / len(class_names), 2)
            for c in class_names:
                theo_dist[c] = {
                    "type": "detectable",
                    "expected_max_count": 1.0,
                    "percentage": pct
                }

        return {
            "is_mocked": is_mocked,
            "generation_date": now_str,
            "config": {
                "width": int(width),
                "height": int(height),
                "renderer": renderer,
                "world_limits": [-1000, 1000, -1000, 1000],
                "rt_subframes": 1
            },
            "performance": {
                "total_frames_requested": int(total_frames),
                "total_frames_generated": int(total_frames),
                "total_attempts": int(total_frames),
                "generation_efficiency_percent": 100.0,
                "total_time_seconds": 0.0,
                "average_time_per_frame_seconds": 0.0,
                "was_interrupted": False
            },
            "content_density": {
                "average_detectables_per_frame": avg_det,
                "average_distractors_per_frame": 0.0,
                "empty_target_frames": int(total_backgrounds),
                "total_detectables_spawned": int(total_objects)
            },
            "domain_randomization": {
                "sky_active": False,
                "terrain_active": False,
                "hdr_intensity_range": [1.0, 1.0],
                "hdr_maps_available": 0,
                "pbr_materials_loaded": 0,
                "object_materials_randomized": [],
                "distractor_materials_randomized": [],
                "distinct_assets_used": {
                    "objects": distinct_objects,
                    "distractors": {}
                }
            },
            "spatial_coverage": {
                "camera_distance_range": [0.0, 0.0],
                "camera_height_range": [0.0, 0.0],
                "objects_max_radius": 0.0,
                "distractor_max_radius": 0.0
            },
            "theoretical_distribution": theo_dist
        }

    @classmethod
    def create_mock_file(cls, filepath, total_frames=0, width=640, height=640, total_objects=0, total_backgrounds=0,
                         class_names=None, renderer="External / Injected (Mocked)"):
        """Creates and commits a physical mocked generation_metadata.json file."""
        instance = cls(filepath)
        instance.data = cls.get_default_mock_data(
            total_frames=total_frames,
            width=width,
            height=height,
            total_objects=total_objects,
            total_backgrounds=total_backgrounds,
            class_names=class_names,
            is_mocked=True,
            renderer=renderer
        )
        instance.commit()
        return Path(filepath)

    @classmethod
    def ensure_generation_metadata(cls, dir_path, default_count=0, default_width=640, default_height=640):
        """
        Ensures that dir_path has a generation_metadata.json file.
        If missing, attempts to discover images to infer count and dimensions,
        creates a mocked generation_metadata.json file on disk, and returns its Path.
        """
        dir_p = Path(dir_path)
        meta_file = dir_p / config.FILE_GEN_META
        if meta_file.exists():
            return meta_file

        # Scan for existing images in dir_p to populate reasonable defaults
        valid_exts = config.VALID_IMAGE_EXTENSIONS
        all_imgs = [p for p in dir_p.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts] if dir_p.exists() else []
        
        frames_count = len(all_imgs) if all_imgs else default_count
        w, h = default_width, default_height
        if all_imgs:
            try:
                import cv2
                sample = cv2.imread(str(all_imgs[0]))
                if sample is not None:
                    h, w = sample.shape[:2]
            except Exception:
                pass

        print(f"🪄 [SimulationMetadata] No {config.FILE_GEN_META} in {dir_p}. Auto-generating mocked metadata ({frames_count} images, {w}x{h})...")
        return cls.create_mock_file(meta_file, total_frames=frames_count, width=w, height=h)

    # --- THE GETTER FOR THE VIEW (HTML) ---
    @staticmethod
    def get_html_summary_from_session(session_data):
        """
        Recibe el bloque en crudo de la sesión y devuelve los visuales 
        y datos aplanados específicos de la simulación 3D.
        Garantiza que cov_cam, cov_dist y cov_obj sean siempre valores numéricos seguros.
        """
        sim_summary = {
            "cov_cam": 0.0,
            "cov_dist": 0.0,
            "cov_obj": 0.0
        }
        if not session_data or not isinstance(session_data, dict):
            return sim_summary

        coverage = session_data.get("spatial_coverage", {})
        if coverage and isinstance(coverage, dict):
            cam_range = coverage.get("camera_distance_range", [0, 0])
            cam_max = cam_range[1] if isinstance(cam_range, (list, tuple)) and len(cam_range) > 1 else 0
            dist_max = coverage.get("distractor_max_radius", 0) or 0
            obj_max = coverage.get("objects_max_radius", 0) or 0
            
            abs_max = max(cam_max, dist_max, obj_max, 1.0)
            
            sim_summary["cov_cam"] = round((cam_max / abs_max) * 50, 2)
            sim_summary["cov_dist"] = round((dist_max / abs_max) * 50, 2)
            sim_summary["cov_obj"] = round((obj_max / abs_max) * 50, 2)
            
        return sim_summary
