import logging
from collections import Counter
from pathlib import Path

# Set up clean logging to track execution metrics and warnings
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SolarDataPipelineTracker:
    def __init__(self, data_dir: Path, class_mapping: dict):
        self.data_dir = data_dir
        self.class_mapping = class_mapping
        
    def validate_and_profile(self, split: str = 'train'):
        """Verifies folder integrity and profiles the internal class distributions."""
        img_dir = self.data_dir / split / 'images'
        label_dir = self.data_dir / split / 'labels'
        
        if not img_dir.exists() or not label_dir.exists():
            logging.error(f"❌ Missing essential folders in split: {split}")
            return False
        
        images = sorted(list(img_dir.glob('*.jpg')))
        labels = sorted(list(label_dir.glob('*.txt')))
        
        logging.info(f"📁 Split [{split}]: Found {len(images)} images and {len(labels)} annotation files.")
        
        # 1. Verify Image-to-Label Pairings
        img_stems = {img.stem for img in images}
        lbl_stems = {lbl.stem for lbl in labels}
        
        mismatches = img_stems.symmetric_difference(lbl_stems)
        if mismatches:
            logging.warning(f"⚠️ Mismatched data found in {split}! Broken pairings detected: {list(mismatches)[:5]}...")
        else:
            logging.info(f"✅ Core asset integrity check complete: All assets are perfectly paired in {split}.")
            
        # 2. Parse YOLO Annotation Text Files for Metrics
        class_counter = Counter()
        total_bounding_boxes = 0
        
        for lbl_file in labels:
            if lbl_file.stat().st_size == 0:  # Skip background samples/clean panels
                continue
                
            with open(lbl_file, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    class_counter[class_id] += 1
                    total_bounding_boxes += 1
                    
        # 3. Print out Results Table
        print(f"\n===== {split.upper()} CLASS DISTRIBUTION PROFILE =====")
        print(f"Total Defective Instances Found: {total_bounding_boxes}")
        print("-" * 50)
        
        for class_id in sorted(self.class_mapping.keys()):
            count = class_counter[class_id]
            class_name = self.class_mapping[class_id]
            percentage = (count / total_bounding_boxes * 100) if total_bounding_boxes > 0 else 0
            print(f" ↳ Class {class_id} [{class_name}]: {count} instances ({percentage:.2f}%)")
            
        print("==================================================\n")
        return True

if __name__ == "__main__":
    # The definitive alphabetical class list from your Roboflow dashboard
    SOLAR_CLASSES = {
        0: "Bird Drop",
        1: "Defective",
        2: "Dusty",
        3: "Electrical Damage",
        4: "Non Defective",
        5: "Physical Damage",
        6: "Snow"
    }

    # Bulletproof Absolute Path Resolution
    current_script_path = Path(__file__).resolve()
    project_root = current_script_path.parent.parent
    absolute_data_path = project_root / "data"
    
    print("\n🔍 --- AUTOMATED DATA LOADER STARTING ---")
    print(f"Targeting data folder at: {absolute_data_path}")
    print("-----------------------------------------\n")
    
    if absolute_data_path.exists():
        tracker = SolarDataPipelineTracker(data_dir=absolute_data_path, class_mapping=SOLAR_CLASSES)
        # Profile both datasets
        tracker.validate_and_profile(split="train")
        tracker.validate_and_profile(split="val")
    else:
        print(f"❌ Error: Can't find the 'data' directory at {absolute_data_path}")