"""Run from the repo root with python -m examples.roughness_si FOLDER --acquire."""
import argparse
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
if __name__ == "__main__":
    os.environ.setdefault("DREME_AUTO_INIT_RAY", "0")

import em_simulation as sim


def acquire(folder):
    # Only create a new folder. Never write into the packaged sample dataset.
    folder.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]/"sample_datasets/Si_rectangular_single_waveguide"
    copyfile(source/"wg_crosssection.lms", folder/"wg_crosssection.lms")
    info = (source/"dataset_info.py").read_text()
    info += """

class DatasetInfo(DatasetInfo):
    def __init__(self):
        super().__init__()
        self.mode_numbers = 4
        self.parameters = {"top_width": np.array([1e-6]), "curvature": np.array([0.])}

    def roughness_walls(self, params):
        from em_simulation import Sidewall
        x = params["top_width"]/2
        # Palik, 1550 nm. The packaged model uses y,z for transverse axes.
        return {
            name: Sidewall((s*x, 0.), (s*x, 200e-9), (s, 0.),
                           3.47637955**2, 1.44400230**2, offset=10e-9, samples=80)
            for name, s in (("left", -1), ("right", 1))
        }
"""
    (folder/"dataset_info.py").write_text(info)
    cfg = sim.RoughnessDatasetConfig(
        include_backscatter=True,
        radiation_solver=sim.HomogeneousRadiation(1.55e-6, 1.44400230),
        q=np.linspace(-2.3e7, 0, 301),
    )
    data = sim.DataUpdater(str(folder), roughness=cfg, hide=True)
    try:
        data.mode.select("FDE")
        data.mode.setanalysis("number of trial modes", 4)
        data.calc_data_point_modified((1e-6, 0.))
        data.save_data()
    finally:
        data.mode.close()


def simulate(folder):
    data = sim.DataUpdater(str(folder), is_testmode=True)
    wg = sim.SingleStraightWaveguide(data, np.float64(1e-6), 10e-6)
    psd = sim.RoughnessPSD.exponential(1e-9, 50e-9)
    run = sim.RoughnessRun(psd=psd, seed=7, include_backscatter=True, include_radiation=True)
    out = sim.Runner(sim.EME(wg, roughness=run)).mode_power_matrix()
    print("Tracked input modes", out.input_modes)
    print("Forward power", out.forward_power)
    print("Reflected power", out.reflected_power)
    print("Estimated radiated fraction (homogeneous exterior)", out.radiated_power)
    stats = sim.roughness_statistics(wg, psd=psd)
    print("Mean roughness-only first-order power", stats.mean_roughness_xt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--acquire", action="store_true", help="Run MODE once in a fresh folder")
    args = parser.parse_args()
    if args.acquire:
        acquire(args.folder.resolve())
    simulate(args.folder.resolve())
