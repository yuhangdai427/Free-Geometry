"""The four test sets of the DVLT benchmark as used in the paper (32 views per scene, sampled uniformly)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    """One DVLT test set: our key, DVLT's name, the number of scenes and the test-script arguments that select it."""

    key: str  # name used by our scripts
    dvlt_name: str  # DVLT's dataset name (its config file and result folder)
    n_scenes: int
    hydra_args: str  # DVLT test-script arguments that select it

    def scene_arg(self, scene: int) -> str:
        """Hydra argument that restricts the test set to scene ``scene``."""
        return f'+data.test_datasets.{self.dvlt_name}.video_id={scene}'


DATASETS = {
    d.key: d
    for d in (
        Dataset('dtu', 'dtu', 22, 'data/test_datasets=[dtu] +data.test_datasets.dtu.max_frames=32'),
        Dataset('eth3d', 'eth3d', 13, 'data/test_datasets=[eth3d] data.test_datasets.eth3d.max_frames=32'),
        Dataset(
            '7scenes',
            'sevenscenes',
            18,
            'data/test_datasets=[sevenscenes] data.test_datasets.sevenscenes.view_sampling=uniform '
            '+data.test_datasets.sevenscenes.max_frames=32',
        ),
        Dataset(
            'scannetpp', 'scannetpp', 50, 'data/test_datasets=[scannetpp] data.test_datasets.scannetpp.max_frames=32'
        ),
    )
}
