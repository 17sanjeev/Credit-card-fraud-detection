"""
Configuration Loader
Loads config.yaml as single source of truth
"""
import yaml
from pathlib import Path


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file"""
    config_path = Path(config_path)
    
    if not config_path.exists():
        # Try parent directory
        config_path = Path("../config.yaml")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    return config


# Load config once as module-level variable
try:
    CONFIG = load_config()
except FileNotFoundError:
    CONFIG = {}
