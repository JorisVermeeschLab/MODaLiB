# On Windows, torch must be loaded before pyarrow (imported by pandas), otherwise c10.dll fails to initialize
import torch  # noqa: F401
