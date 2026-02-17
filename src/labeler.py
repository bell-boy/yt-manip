from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2 as cv
import numpy as np
from cv2.typing import MatLike
from numpy import ndarray
from scenedetect import ContentDetector, FrameTimecode, detect
from vllm import LLM, SamplingParams, StructuredOutputParams
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)


@dataclass
class SegmentLabel:
    has_hand: bool
    performing_manipulation: bool
    description: str


SEGMENT_LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "performing_manipulation": {"type": "boolean"},
        "description": {"type": "string"},
    },
    "required": ["has_hand", "performing_manipulation"],
    "additionalProperties": False,
}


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


ANNOTATION_PROMPT = """Indicate whether there is a hand performing manipulation in the video. If there is, describe the hand and the manipulation in detail. If there are multiple hands, describe each of them. Be as detailed as possible."""
QWEN_VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"

ANNOTATION_MESSAGE = [
    {
        "role": "user",
        "content": f"{QWEN_VIDEO_PLACEHOLDER}\n{ANNOTATION_PROMPT}",
    }
]


def annotate_video(
    frames: List[MatLike],
    model: LLM,
) -> str:
    frames = [cv.cvtColor(f, cv.COLOR_BGR2RGB) for f in frames]
    frames = [np.asarray(f, dtype=np.uint8) for f in frames]
    structured_output = StructuredOutputParams(json=SEGMENT_LABEL_SCHEMA)
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=256,
        structured_output=structured_output,
    )
    metadata = {
        "fps": 60,
        "total_num_frames": len(frames),
        "frames_indices": list(range(len(frames))),
        "do_sample_frames": False,
        "duration": len(frames) / 60,
        "video_backend": "opencv",
    }
    prompt = model.get_tokenizer().apply_chat_template(
        ANNOTATION_MESSAGE,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"video": (frames, metadata)},
    }
    output = model.generate(
        [inputs],
        sampling_params=sampling_params,
    )
    return output[0].outputs[0].text


def label_segments(
    video_path: str,
    cuts: List[Tuple[FrameTimecode, FrameTimecode]],
    pipeline: WiLorHandPose3dEstimationPipeline,
    model: LLM,
    sample_rate: int = 1,
) -> List[SegmentLabel]:
    print(f"Labeling segments for video: {video_path}")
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
            if not ret:
                print(
                    "Failed to read frame at position:",
                    video.get(cv.CAP_PROP_POS_FRAMES),
                )
                break
            frames.append(frame)
            outputs = WilorOutput(pipeline.predict(frame))
            if len(outputs) > 0:
                has_hand = True
        description = "No hand detected."
        if has_hand and len(frames) > 0:
            description = annotate_video(frames, model)

        labels.append(
            SegmentLabel(
                has_hand=has_hand,
                description=description,
            )
        )
    return labels
