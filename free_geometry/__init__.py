"""Free Geometry: test-time adaptation of feed-forward 3D reconstruction models from their own consensus.

free_geometry.method         the method: consensus target, students, losses, trainable parameters, adaptation loop
free_geometry.models         one adapter per model (VGGT, DA3-G, VGGT-Omega, Pi3, DVLT) behind one interface
free_geometry.tta_baselines  TCO, Test3R, Self-Geometry for VGGT and DA3-G
free_geometry.benchmark      DVLT benchmark entry classes, runner and tables
free_geometry.config         typed configuration (the paper's protocol)
"""
