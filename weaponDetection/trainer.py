import hydra
import shutil
import json
from omegaconf import DictConfig
from weaponDetection.models.models import YOLOWeaponDetector
from weaponDetection.utils.utils import get_logger
from weaponDetection.utils.gcp_utils import access_secret_version
from weaponDetection.utils.data_utils import get_raw_data_with_version
from weaponDetection.config_schemas.model_config_schema import setup_config
from pathlib import Path

logger = get_logger(__name__)

setup_config()

@hydra.main(config_path="configs", config_name="model_training_config", version_base=None)
def trainer(cfg: DictConfig) -> None:
    logger.info("Starting YOLO weapon detection training pipeline")
    logger.info(f"Model: {cfg.model_name}")
    logger.info(f"Dataset: {cfg.dataset.data_yaml}")
    
    logger.info("Fetching raw data from DVC remote repository")
    version = "v1"
    data_local_save_dir = "data/"
    dvc_remote_repo = "https://github.com/TanmayPatel2809/weaponDetection-data.git"
    dvc_data_folder = "data/raw"
    github_user_name = "TanmayPatel2809"
    


    github_access_token = access_secret_version(
        cfg.infrastructure.project_id, 
        "github-access-token"
    )
    get_raw_data_with_version(
        version=version,
        data_local_save_dir=data_local_save_dir,
        dvc_remote_repo=dvc_remote_repo,
        dvc_data_folder=dvc_data_folder,
        github_user_name=github_user_name,
        github_access_token=github_access_token
    )
    logger.info(f"Raw data fetched to {data_local_save_dir}")
    
    logger.info(f"Initializing YOLO model from {cfg.model_name}")
    detector = YOLOWeaponDetector(model_path=cfg.model_name)
    
    data_yaml_path = Path(cfg.dataset.data_yaml)
    if not data_yaml_path.exists():
        logger.error(f"Dataset configuration not found: {cfg.dataset.data_yaml}")
        raise FileNotFoundError(f"Dataset configuration not found: {cfg.dataset.data_yaml}")
    
    logger.info("Starting training...")
    logger.info(f"Epochs: {cfg.training_params.epochs}")
    logger.info(f"Image size: {cfg.training_params.imgsz}")
    logger.info(f"Batch size: {cfg.training_params.batch}")
    logger.info(f"Device: {cfg.training_params.device}")
    
    results = detector.train(
        data_yaml_path=str(data_yaml_path),
        epochs=cfg.training_params.epochs,
        imgsz=cfg.training_params.imgsz,
        batch=cfg.training_params.batch,
        device=cfg.training_params.device,
        cache=cfg.training_params.cache,
        amp=cfg.training_params.amp,
        workers=cfg.training_params.workers,
        augment=cfg.training_params.augment,
        mosaic=cfg.training_params.mosaic,
        mixup=cfg.training_params.mixup,
        copy_paste=cfg.training_params.copy_paste,
        erasing=cfg.training_params.erasing,
        hsv_h=cfg.training_params.hsv_h,
        hsv_s=cfg.training_params.hsv_s,
        hsv_v=cfg.training_params.hsv_v,
        optimizer=cfg.training_params.optimizer,
        lr0=cfg.training_params.lr0,
        lrf=cfg.training_params.lrf,
        momentum=cfg.training_params.momentum,
        weight_decay=cfg.training_params.weight_decay,
        warmup_epochs=cfg.training_params.warmup_epochs,
        patience=cfg.training_params.patience,
        name=cfg.training_params.name,
        verbose=cfg.training_params.verbose,
    )
    
    logger.info("Training completed!")
    
    validation_metrics = {}
    if cfg.log_metrics:
        logger.info("Running validation...")
        validation_metrics = detector.validate()
        logger.info(f"Validation metrics:")
        logger.info(f"  mAP50: {validation_metrics['mAP50']:.4f}")
        logger.info(f"  mAP50-95: {validation_metrics['mAP50-95']:.4f}")
        logger.info(f"  Precision: {validation_metrics['precision']:.4f}")
        logger.info(f"  Recall: {validation_metrics['recall']:.4f}")
    
    logger.info("Running evaluation on test data...")
    test_img_path = Path(cfg.dataset.test_dir) / "images"
    if not test_img_path.exists():
        logger.warning(f"Test images directory not found: {test_img_path}")
        test_metrics = {}
    else:
        test_metrics = detector.validate(data=str(data_yaml_path), split='test')
        logger.info(f"Test metrics:")
        logger.info(f"  mAP50: {test_metrics['mAP50']:.4f}")
        logger.info(f"  mAP50-95: {test_metrics['mAP50-95']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall: {test_metrics['recall']:.4f}")
    
    evaluate_dir = Path("Evaluate")
    if evaluate_dir.exists():
        logger.info(f"Cleaning existing Evaluate directory: {evaluate_dir}")
        shutil.rmtree(evaluate_dir)
    evaluate_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Created Evaluate directory: {evaluate_dir}")
    
    evaluation_results = {
        "validation_metrics": {
            "mAP50": float(validation_metrics.get('mAP50', 0)),
            "mAP50-95": float(validation_metrics.get('mAP50-95', 0)),
            "precision": float(validation_metrics.get('precision', 0)),
            "recall": float(validation_metrics.get('recall', 0))
        },
        "test_metrics": {
            "mAP50": float(test_metrics.get('mAP50', 0)),
            "mAP50-95": float(test_metrics.get('mAP50-95', 0)),
            "precision": float(test_metrics.get('precision', 0)),
            "recall": float(test_metrics.get('recall', 0))
        }
    }
    
    eval_results_path = evaluate_dir / "evaluation_results.json"
    with open(eval_results_path, 'w') as f:
        json.dump(evaluation_results, f, indent=4)
    logger.info(f"Evaluation results saved to {eval_results_path}")
    
    artifacts_dir = Path("artifacts")
    if artifacts_dir.exists():
        logger.info(f"Cleaning existing artifacts directory: {artifacts_dir}")
        shutil.rmtree(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Created artifacts directory: {artifacts_dir}")
    
    model_save_path = artifacts_dir / "yolo_tuned.pt"
    logger.info(f"Saving trained model to {model_save_path}")
    detector.save_model(str(model_save_path))
    logger.info(f"Model saved successfully to {model_save_path}")
    
    if cfg.gcs.model_save_path:
        gcs_path = f"{cfg.gcs.gcs_base_path}/{cfg.gcs.model_save_path}"
        logger.info(f"Saving model to GCS: {gcs_path}")
        try:
            detector.save_model(gcs_path)
            logger.info("Model successfully saved to GCS")
        except Exception as e:
            logger.error(f"Failed to save model to GCS: {e}")
    
    logger.info("Training pipeline completed successfully!")
    logger.info(f"Model saved: {model_save_path}")
    logger.info(f"Evaluation results saved: {eval_results_path}")


if __name__ == "__main__":
    trainer()
