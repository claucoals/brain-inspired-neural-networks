"""Punto di ingresso del progetto: orchestra le fasi della pipeline tramite una CLI a step."""

import argparse

from src import active_inference, comparison, data_loading, dcm_inversion, pc_training, robustness


def run_data():
    data_loading.download_dataset()
    data_loading.extract_roi_timeseries()


def run_dcm():
    dcm_inversion.fit_dcm()


def run_pc():
    pc_training.train_pc_network()


def run_compare():
    comparison.compare_connectivity()


def run_active_inference():
    active_inference.run_active_inference_demo()


def run_robustness():
    robustness.run_robustness_check()


STEPS = {
    "data": run_data,
    "dcm": run_dcm,
    "pc": run_pc,
    "compare": run_compare,
    "robustness": run_robustness,
    "active_inference": run_active_inference,
}


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline DCM vs Predictive Coding sul dataset SPM Attention to Visual Motion."
    )
    parser.add_argument(
        "--step",
        choices=[*STEPS.keys(), "all"],
        required=True,
        help="Fase della pipeline da eseguire",
    )
    args = parser.parse_args()

    if args.step == "all":
        for step_fn in STEPS.values():
            step_fn()
    else:
        STEPS[args.step]()


if __name__ == "__main__":
    main()
