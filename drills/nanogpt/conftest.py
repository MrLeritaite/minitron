import sys
from pathlib import Path

import pytest
import torch

# make `import step03_head` etc. work no matter where pytest is run from
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
