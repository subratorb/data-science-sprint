import logging
import yaml
from pathlib import Path
from ultralytics import YOLO

# Setup clean logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SolarPipelineTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        self.project_root = Path(__file__).resolve().parent.parent
        self.config_path = self.project_root / config_path
        self.config = self.load_config()
        
    def load_config(self):
        """Safely loads pipeline parameters from YAML."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file missing at: {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)
            
    def prepare_pipeline_yaml(self):
        """Dynamically creates the dataset routing file required by YOLO."""
        yolo_data_config = {
            'path': str((self.project_root / "data").resolve()), 
            'train': 'train/images',
            'val': 'val/images',
            'names': {i: name for i, name in enumerate(self.config['dataset']['class_names'])}
        }
        
        output_yaml_path = self.project_root / "data" / "pipeline_data.yaml"
        with open(output_yaml_path, 'w') as f:
            yaml.dump(yolo_data_config, f, default_flow_style=False)
            
        logging.info(f"Generated dynamic dataset mapping at: {output_yaml_path}")
        return output_yaml_path

    def run_training(self):
        """Initializes the architecture and runs the training loop."""
        logging.info("Initializing Solar Defect Pipeline Training Engine...")
        
        yolo_yaml = self.prepare_pipeline_yaml()
        model_name = self.config['training']['model_architecture']
        model = YOLO(model_name)
        
        logging.info(f"Loaded weights: {model_name} | Target Device: {self.config['training']['device']}")
        
        # Trigger training using parameters decoupled from config.yaml
        model.train(
            data=str(yolo_yaml.resolve()),
            epochs=self.config['training']['epochs'],
            batch_size=self.config['training']['batch_size'],
            imgsz=self.config['training']['img_size'],
            device=self.config['training']['device'],
            lr0=self.config['training']['learning_rate'],
            project=str((self.project_root / "runs").resolve()),
            name="solar_defect_run"
        )
        logging.info("🎉 Training run step completed successfully!")

if __name__ == "__main__":
    trainer = SolarPipelineTrainer()
    trainer.run_training()