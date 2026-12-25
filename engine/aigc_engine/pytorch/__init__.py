"""The engine's models on PyTorch: Windows (and Linux) with an NVIDIA card through CUDA or an AMD card through ROCm.

The Mac runs the same models on MLX. Both read the same checkpoints (mflux's 8-bit MLX files), draw the same noise for a
seed and follow the same steps, so a picture asked for with the same seed comes out alike on either. What does not
touch a model (cutting out, masks, pasting back) is shared and lives one folder up."""
