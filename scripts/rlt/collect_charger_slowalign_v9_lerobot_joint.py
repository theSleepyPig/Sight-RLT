#!/usr/bin/env python3
"""Collect three-view black-pin Charger v9 recovery100x4 demonstrations."""

# ruff: noqa: SLF001

from __future__ import annotations

import os

import numpy as np

from scripts.rlt import collect_centeredpeg_recovery_lerobot_joint as collector
from scripts.rlt.augment_charger_v6_sidecam import CAMERA_ENV as V8_CAMERA_ENV
from scripts.rlt.collect_charger_slowalign_v6_lerobot_joint import _configure_charger_full_insert


def _configure_charger_v9(upstream, widepeg_env) -> None:
    """Reuse v6 validation while recording the third view in the first pass."""

    _configure_charger_full_insert(upstream, widepeg_env)
    build_two_view_frames = upstream._build_frames

    def build_three_view_frames(**kwargs):
        frames = build_two_view_frames(**kwargs)
        records = kwargs["records"]
        if len(frames) != len(records) - 1:
            raise ValueError("Three-view frame alignment differs from action count")
        for frame, record in zip(frames, records[:-1], strict=True):
            side = upstream._camera_image(record.obs, "side_camera")
            if side is None:
                raise ValueError("side_camera is missing from a v9 collection observation")
            frame["side_image"] = np.asarray(side, dtype=np.uint8)
        return frames

    def create_three_view_dataset(
        *,
        repo_id,
        image_shape,
        wrist_image_shape,
        fps,
        image_writer_threads,
        image_writer_processes,
    ):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset.create(
            repo_id=repo_id,
            robot_type="panda",
            fps=fps,
            features={
                "image": {
                    "dtype": "image",
                    "shape": image_shape,
                    "names": ["height", "width", "channel"],
                },
                "wrist_image": {
                    "dtype": "image",
                    "shape": wrist_image_shape,
                    "names": ["height", "width", "channel"],
                },
                "side_image": {
                    "dtype": "image",
                    "shape": image_shape,
                    "names": ["height", "width", "channel"],
                },
                "state": {"dtype": "float32", "shape": (9,), "names": ["state"]},
                "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]},
            },
            image_writer_threads=image_writer_threads,
            image_writer_processes=image_writer_processes,
        )

    def make_three_view_video_frame(frame):
        views = [upstream._video_view(frame[key]) for key in ("image", "wrist_image", "side_image")]
        height = max(view.shape[0] for view in views)
        views = [upstream._pad_to_height(view, height) for view in views]
        # 8 px keeps the three-view canvas width at 1168, avoiding an implicit
        # macroblock resize by the video encoder (3 * 384 + 2 * 8).
        gap = np.full((height, 8, 3), 32, dtype=np.uint8)
        return np.concatenate([views[0], gap, views[1], gap, views[2]], axis=1)

    upstream._build_frames = build_three_view_frames
    upstream._create_dataset = create_three_view_dataset
    upstream._make_video_frame = make_three_view_video_frame


def main() -> None:
    # Match every v8 camera knob explicitly.  Do not rely on PlugCharger's
    # defaults: its main-camera default intentionally differs from the v8
    # train/eval contract even though wrist and side defaults happen to match.
    os.environ.update(V8_CAMERA_ENV)
    os.environ["OPENPI_MANISKILL_CHARGER_PEG_COLOR"] = "0.02 0.02 0.02 1.0"
    os.environ["OPENPI_CHARGER_LOCK_OFFICIAL_GRASP"] = "1"
    # V6/V8 grasp-range parameters: longitudinal offsets relative to the OBB center.
    os.environ["OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_RANGE_M"] = "0.012"
    os.environ["OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_MIN_M"] = "-0.012"
    os.environ["OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_MAX_M"] = "0.009"
    os.environ["OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_Y_RANGE_M"] = "0"
    os.environ["OPENPI_CHARGER_GRIPPER_CLOSE_STEPS"] = "12"
    os.environ["OPENPI_CHARGER_SLOWALIGN_CONTACT_HARD_GATE"] = "0"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_HARD_GATE"] = "0"
    os.environ["OPENPI_CHARGER_SLOWALIGN_PREINSERT_HARD_GATE"] = "0"
    os.environ["OPENPI_CHARGER_SLOWALIGN_PERTURBED_PREINSERT_MAX_CORRECTIONS"] = "1"
    os.environ["OPENPI_CHARGER_SLOWALIGN_PREINSERT_MAX_CORRECTIONS"] = "4"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_MAX_CORRECTIONS"] = "2"
    os.environ["OPENPI_CHARGER_SLOWALIGN_CONTACT_MAX_CORRECTIONS"] = "2"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_POSITION_TOLERANCE"] = "0.002"
    os.environ["OPENPI_CHARGER_SLOWALIGN_COMPLETE_AFTER_SUCCESS"] = "1"
    os.environ["OPENPI_CHARGER_SLOWALIGN_FINAL_HARD_GATE"] = "1"
    # The fourth trajectory contains three extra recovery moves.  Keep the
    # ordinary v6/v8 cap untouched and grant v9 only enough room for them.
    os.environ["OPENPI_CHARGER_SLOWALIGN_MAX_ACCEPTED_FRAMES"] = "420"

    collector.RECOVERY_MODULE = "scripts.rlt.charger_slowalign_v9_motionplan"
    collector.DEFAULT_REPO_ID = "maniskill_plugcharger_joint_recovery100x4_slowalign_v9"
    collector.DEFAULT_ENV_SEEDS = tuple(range(7, 107))
    collector.DEFAULT_VARIANT_IDS = (0, 10, 11, 12)
    collector.DEFAULT_VIDEO_VARIANT_IDS = (0, 10, 11, 12)
    collector.DEFAULT_TASK = "insert the charger into the receptacle"
    collector.COLLECTOR_DESCRIPTION = (
        "Collect three-view PlugCharger v9 demonstrations with 3 mm insertion "
        "steps and one shallow recovery trajectory per fixed scene."
    )
    collector.INTERLEAVE_SELECTION_AND_COLLECTION = True
    collector._configure_collector = _configure_charger_v9
    collector.main()


if __name__ == "__main__":
    main()
