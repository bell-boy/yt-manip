from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cv2 as cv
from cv2.typing import MatLike
from numpy import ndarray
from scenedetect import ContentDetector, FrameTimecode, detect
from vllm import LLM, SamplingParams
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)


@dataclass
class SegmentLabel:
    has_hand: bool
    description: str


class WilorOutput:
    hand_bboxes: List[ndarray]
    is_rights: List[bool]

    def __init__(self, output: List[Dict[str, List[ndarray] | List[bool]]]) -> None:
        self.hand_bboxes = [d["hand_bbox"] for d in output]  # pyright: ignore
        self.is_rights = [d["is_right"] for d in output]  # pyright: ignore

    def __len__(self) -> int:
        return len(self.hand_bboxes)


def segment_video(
    video_path: str,
) -> Tuple[str, List[Tuple[FrameTimecode, FrameTimecode]]]:
    cuts = detect(video_path, ContentDetector(), show_progress=True)
    return video_path, cuts


ANNOTATION_PROMPT = (
    """Describe the action of the hand(s) in the following video segment."""
)


def annotate_video(
    frames: List[MatLike],
    model: LLM,
    sampling_params: SamplingParams,
) -> str:
    inputs = {"prompt": ANNOTATION_PROMPT, "multi_modal_data": {"video": frames}}
    output = model.generate(
        inputs,
        sampling_params=sampling_params,
    )
    return output[0].outputs[0].text


def label_segments(
    video_path: str,
    cuts: List[Tuple[FrameTimecode, FrameTimecode]],
    pipeline: WiLorHandPose3dEstimationPipeline,
    model: LLM,
    sampling_params: SamplingParams = SamplingParams(
        temperature=0.7,
        max_tokens=256,
    ),
    sample_rate: int = 1,
) -> List[SegmentLabel]:
    video = cv.VideoCapture(video_path)
    labels: List[SegmentLabel] = []
    for start, end in cuts:
        start_frame = start.get_frames()
        end_frame = end.get_frames()
        video.set(cv.CAP_PROP_POS_FRAMES, start_frame)
        has_hand = False
        frames: List[MatLike] = []
        while int(video.get(cv.CAP_PROP_POS_FRAMES)) != end_frame:
            for _ in range(sample_rate - 1):
                video.read()
            ret, frame = video.read()
            frames.append(frame)
            if not ret:
                break
            outputs = WilorOutput(pipeline.predict(frame))
            if len(outputs) > 0:
                has_hand = True
                break
        labels.append(
            SegmentLabel(
                has_hand=has_hand,
                description=annotate_video(frames, model, sampling_params),
            )
        )
    return labels
