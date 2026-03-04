from hydra.core.config_store import ConfigStore
from pydantic.dataclasses import dataclass
from omegaconf import MISSING
from typing import Optional, Union
from weaponDetection.config_schemas.infrastructure.gcp_schema import GCPConfig


@dataclass
class YOLOTrainingParams:
    epochs: int = 50
    imgsz: int = 480
    batch: int = 16
    device: Union[int, str] = 0
    
    cache: Union[bool, str] = "disk"
    amp: bool = False
    workers: int = 8
    
    augment: bool = True
    mosaic: float = 1.0
    mixup: float = 0.1
    copy_paste: float = 0.1
    erasing: float = 0.5
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    
    optimizer: str = "SGD"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 3
    
    patience: int = 15
    
    name: str = "weapon_detection"
    verbose: bool = True


@dataclass
class DatasetConfig:
    data_dir: str = "data/weaponDetection"
    data_yaml: str = "data/weaponDetection/data.yaml"
    train_dir: str = "data/weaponDetection/train"
    val_dir: str = "data/weaponDetection/valid"
    test_dir: str = "data/weaponDetection/test"


@dataclass
class GCSConfig:
    gcs_base_path: str = "gs://my_bucket_2003/weapon_detection_models"
    model_save_path: str = "models/weapon_detector.pt"
    dataset_path: Optional[str] = None


@dataclass
class ModelConfig:
    model_name: str = "yolo26n.pt"
    training_params: YOLOTrainingParams = YOLOTrainingParams()
    dataset: DatasetConfig = DatasetConfig()
    gcs: GCSConfig = GCSConfig()
    local_model_save_path: str = "artifacts/yolo_tuned.pt"
    runs_dir: str = "runs/detect"
    log_metrics: bool = True
    infrastructure: GCPConfig = GCPConfig()


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(name="model_config_schema", node=ModelConfig)
