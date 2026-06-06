from pathlib import Path

import kagglehub

kagglehub.dataset_download(
    "schran/insurance-premium-prediction",
    output_dir=f"{Path(__file__).parent / Path('data')}",
    force_download=True
)
