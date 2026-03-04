import os
import gcsfs
from pathlib import Path
from typing import Optional, Dict, Any
from ultralytics import YOLO


class YOLOWeaponDetector:
    
    def __init__(self, model_path: str = "yolo26n.pt"):
        self.model = YOLO(model_path)
        self.results = None
        self.metrics = {}
    
    def train(
        self,
        data_yaml_path: str,
        epochs: int = 50,
        imgsz: int = 480,
        batch: int = 16,
        device: int = 0,
        **kwargs
    ) -> Any:
        self.results = self.model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            **kwargs
        )
        return self.results
    
    def validate(self, **kwargs) -> Dict[str, float]:
        val_results = self.model.val(**kwargs)
        
        metrics = {
            'mAP50': val_results.box.map50,
            'mAP50-95': val_results.box.map,
            'precision': val_results.box.mp,
            'recall': val_results.box.mr,
        }
        
        self.metrics = metrics
        
        return metrics
    
    def predict(self, source: str, **kwargs) -> Any:
        return self.model.predict(source, **kwargs)
    
    def export(self, format: str = "onnx", **kwargs) -> str:
        return self.model.export(format=format, **kwargs)
    
    def save_model(self, path: str) -> None:
        if path.startswith("gs://"):
            temp_path = "/tmp/model_temp.pt"
            self.model.save(temp_path)
            
            fs = gcsfs.GCSFileSystem()
            with open(temp_path, 'rb') as f:
                with fs.open(path, 'wb') as gcs_f:
                    gcs_f.write(f.read())
            
            os.remove(temp_path)
        else:
            save_path = Path(path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(path)
    
    def load_model(self, path: str) -> None:
        if path.startswith("gs://"):
            fs = gcsfs.GCSFileSystem()
            temp_path = "/tmp/model_download.pt"
            
            with fs.open(path, 'rb') as gcs_f:
                with open(temp_path, 'wb') as f:
                    f.write(gcs_f.read())
            
            self.model = YOLO(temp_path)
            os.remove(temp_path)
        else:
            self.model = YOLO(path)
    
    def get_model_info(self) -> Dict[str, Any]:
        return self.model.info()