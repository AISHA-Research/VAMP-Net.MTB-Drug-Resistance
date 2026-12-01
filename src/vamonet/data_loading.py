import pickle

import numpy as np

# Maps a drug code to the expected data filename inside --data-dir.
# Update / extend this mapping to match your own data layout.
DATA_FILENAMES = {
    "RIF": "RIF_data.pkl",
    "DLM": "DLM_data.pkl",
    "INH": "INH_data.pkl",
    "EMB": "EMB_data.pkl",
    "RFB": "RFB_data.pkl",
    "BDQ": "BDQ_data.pkl",
}


def get_data_path(drug_name: str, data_dir: str) -> str:
    """Resolve the pickle path for a given drug code inside `data_dir`."""
    filename = DATA_FILENAMES.get(drug_name, DATA_FILENAMES["RFB"])
    return f"{data_dir.rstrip('/')}/{filename}"


def load_and_inspect_data(data_path, drug_name: str = ""):
    """Load the {drug_name} resistance data and inspect its structure"""
    print(f"Loading {drug_name} resistance data...")

    try:
        with open(data_path, "rb") as f:
            data = pickle.load(f)

        print("Data loaded successfully!")
        print(f"Data type: {type(data)}")

        # Detailed inspection
        if isinstance(data, dict):
            print(f"\nDictionary with {len(data)} keys:")
            for key, value in data.items():
                print(f"  {key}:")
                print(f"     Type: {type(value)}")
                if hasattr(value, "shape"):
                    print(f"     Shape: {value.shape}")
                elif hasattr(value, "__len__"):
                    print(f"     Length: {len(value)}")

                # Show sample data
                if isinstance(value, (list, tuple)) and len(value) > 0:
                    print(f"     Sample: {value[0] if not hasattr(value[0], '__len__') else f'First item type: {type(value[0])}'}")
                elif isinstance(value, np.ndarray) and value.size > 0:
                    print(f"     Sample: {value.flat[:3]}...")
                print()

        elif hasattr(data, "shape"):
            print(f"Data shape: {data.shape}")
            print(f"Data dtype: {data.dtype}")
            if data.size > 0:
                print(f"Sample values: {data.flat[:5]}...")

        return data

    except Exception as e:
        print(f"Error loading data: {e}")
        return None
